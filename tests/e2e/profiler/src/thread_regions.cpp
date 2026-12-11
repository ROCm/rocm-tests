// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Kernel launches from a second thread while rocprofv3 --selected-regions collection is paused and resumed.
//
//   thread_regions <toggles> <toggle 0|1> <thread|single> [hang_report_s=30]
//
// thread: a launcher thread submits atomic-increment kernels on the null stream (synchronizing every 100) while the
//         main thread calls roctxProfilerResume(0) / roctxProfilerPause(0) <toggles> times (5 ms on, 2 ms off; with
//         toggle 0 it only sleeps for the same time).
// single: the main thread launches for the same time; no roctx calls.
// Every launch adds exactly 1 with atomicAdd, so the device counter must equal the number of launches.
//
// Checks: every launch is followed by hipGetLastError() and counted only when it returned hipSuccess; every
// hipDeviceSynchronize(), hipMalloc/hipMemset/hipMemcpy and every roctxProfilerResume/Pause return value is checked.
// A watchdog prints "HANG stage=<launch|sync|final_sync> progress=<n>" once when the launcher makes no progress for
// hang_report_s seconds (the process keeps waiting; the runner kills it).
//
// Prints "CASE launches=<n> counted=<c> diff=<n-c> launch_errors=<e> sync_errors=<e> roctx_errors=<e> first_error=<name>"
// Exit: 0 counter equals launches and no API error; 1 counter differs and no API error (the defect: kernels that
// were launched successfully never ran); 2 an API call failed (the run cannot be judged).
#include <hip/hip_runtime.h>
#include <rocprofiler-sdk-roctx/roctx.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#define CHECK(x)                                                                                   \
    do                                                                                             \
    {                                                                                              \
        hipError_t e_ = (x);                                                                       \
        if(e_ != hipSuccess)                                                                       \
        {                                                                                          \
            printf("CASE error=%s:%s\n", #x, hipGetErrorString(e_));                               \
            return 2;                                                                              \
        }                                                                                          \
    } while(0)

__global__ void k_inc(unsigned* c)
{
    if(threadIdx.x == 0) atomicAdd(c, 1u);
}

enum stage_t : int
{
    STAGE_LAUNCH = 0,
    STAGE_SYNC   = 1,
    STAGE_FINAL  = 2,
    STAGE_DONE   = 3
};
static const char* stage_name[] = {"launch", "sync", "final_sync", "done"};

int main(int argc, char** argv)
{
    int  toggles = argc > 1 ? atoi(argv[1]) : 200;
    bool toggle  = !(argc > 2 && argv[2][0] == '0');
    bool single  = argc > 3 && !strcmp(argv[3], "single");
    int  hang_s  = argc > 4 ? atoi(argv[4]) : 30;

    unsigned* c = nullptr;
    CHECK(hipMalloc(&c, sizeof(unsigned)));
    CHECK(hipMemset(c, 0, sizeof(unsigned)));
    CHECK(hipDeviceSynchronize());

    unsigned long               n = 0, launch_errors = 0, sync_errors = 0;
    std::atomic<unsigned long>  progress{0};
    std::atomic<int>            stage{STAGE_LAUNCH};
    hipError_t                  first_error = hipSuccess;
    auto note = [&](hipError_t e, unsigned long& count) {
        if(e == hipSuccess) return;
        if(launch_errors + sync_errors == 0) first_error = e;
        ++count;
    };
    auto launch_one = [&] {
        stage = STAGE_LAUNCH;
        hipLaunchKernelGGL(k_inc, dim3(1), dim3(64), 0, 0, c);
        hipError_t e = hipGetLastError();
        if(e == hipSuccess)
            ++n;
        else
            note(e, launch_errors);
        progress.fetch_add(1, std::memory_order_relaxed);
        if(n > 0 && n % 100 == 0 && e == hipSuccess)
        {
            stage = STAGE_SYNC;
            note(hipDeviceSynchronize(), sync_errors);
            progress.fetch_add(1, std::memory_order_relaxed);
        }
    };

    // main thread (toggling) progress, so a hang inside roctxProfilerResume/Pause is reported too
    static const char* main_stage_name[] = {"resume", "pause", "sleep", "join", "done"};
    std::atomic<unsigned long> main_progress{0};
    std::atomic<int>           main_stage{2};

    std::atomic<bool> finished{false};
    std::thread       watchdog([&] {
        unsigned long last = progress.load(), still = 0, mlast = main_progress.load(), mstill = 0;
        bool          reported = false, mreported = false;
        while(!finished)
        {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            unsigned long now = progress.load(), mnow = main_progress.load();
            still  = (now == last) ? still + 1 : 0;
            mstill = (mnow == mlast) ? mstill + 1 : 0;
            last   = now;
            mlast  = mnow;
            if(!reported && hang_s > 0 && still >= (unsigned long) hang_s && stage != STAGE_DONE)
            {
                printf("HANG launcher stage=%s progress=%lu no progress for %d s\n", stage_name[stage.load()], now,
                       hang_s);
                fflush(stdout);
                reported = true;
            }
            if(!mreported && hang_s > 0 && mstill >= (unsigned long) hang_s && main_stage < 3)
            {
                printf("HANG main stage=%s toggles_done=%lu no progress for %d s\n",
                       main_stage_name[main_stage.load()], mnow, hang_s);
                fflush(stdout);
                mreported = true;
            }
        }
    });

    unsigned long roctx_errors = 0;
    if(single)
    {
        main_stage = 4;
        auto t0    = std::chrono::steady_clock::now();
        while(std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(7 * toggles))
            launch_one();
    }
    else
    {
        std::atomic<bool> stop{false};
        std::thread       launcher([&] {
            while(!stop)
                launch_one();
            stage = STAGE_FINAL;
            note(hipDeviceSynchronize(), sync_errors);
            progress.fetch_add(1, std::memory_order_relaxed);
        });
        for(int i = 0; i < toggles; ++i)
        {
            main_stage = 0;
            if(toggle && roctxProfilerResume(0) != 0) ++roctx_errors;
            main_stage = 2;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            main_stage = 1;
            if(toggle && roctxProfilerPause(0) != 0) ++roctx_errors;
            main_stage = 2;
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            main_progress.fetch_add(1, std::memory_order_relaxed);
        }
        main_stage = 3;
        stop       = true;
        launcher.join();
        main_stage = 4;
    }
    stage = STAGE_FINAL;
    note(hipDeviceSynchronize(), sync_errors);
    stage    = STAGE_DONE;
    finished = true;
    watchdog.join();

    unsigned h = 0;
    CHECK(hipMemcpy(&h, c, sizeof(unsigned), hipMemcpyDeviceToHost));
    bool api_error = launch_errors + sync_errors + roctx_errors > 0;
    printf("CASE launches=%lu counted=%u diff=%ld launch_errors=%lu sync_errors=%lu roctx_errors=%lu first_error=%s\n",
           n, h, (long) n - (long) h, launch_errors, sync_errors, roctx_errors, hipGetErrorName(first_error));
    fflush(stdout);
    if(api_error) return 2;
    return n == h ? 0 : 1;
}

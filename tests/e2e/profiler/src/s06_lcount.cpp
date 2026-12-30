// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Workload of the multi-GPU all-reduce hang scenario. Kernel launches with a known count, without RCCL: does every launched kernel run?
//   s06_lcount [seconds=8] [sync_every=100]
// One thread, one stream per visible GPU. For <seconds> the thread launches, round robin over the GPUs, a one-wave
// kernel that atomically adds 1 to a counter in that GPU's memory, and synchronizes every stream after every
// <sync_every> rounds. At the end each GPU's counter must equal the number of launches on that GPU.
// A launch is counted as launched if hipGetLastError() returns hipSuccess after it, else as failed (with the first
// error printed once per GPU); every other call is checked (exit 2 on failure, so a test failure cannot look like the
// defect).
// Prints "GPU g launched=<n> ran=<m> lost=<n-m> failed=<f>" per GPU and
// "DONE launched=<n> lost=<k> failed=<f> ok=<0|1> extra=<e> idle_gpus=<i>": extra = kernel runs beyond the launches
// (a counter above its GPU's launches), idle_gpus = GPUs with neither a launch nor a failed launch (or no GPU at
// all); ok=1 only when lost, failed, extra and idle_gpus are all 0.
// Exit 0 when ok, 1 when a launched kernel did not run (lost>0), 3 when launches failed (and none was lost), 4 when
// only extra runs or idle GPUs make the count wrong.
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x)                                                                                   \
    do                                                                                             \
    {                                                                                              \
        hipError_t e_ = (x);                                                                       \
        if(e_ != hipSuccess)                                                                       \
        {                                                                                          \
            printf("ERROR %s failed: %s (line %d)\n", #x, hipGetErrorString(e_), __LINE__);        \
            fflush(stdout);                                                                        \
            exit(2);                                                                               \
        }                                                                                          \
    } while(0)

__global__ void inc(unsigned long long* c) { if(threadIdx.x == 0) atomicAdd(c, 1ull); }

int main(int argc, char** argv)
{
    const double secs       = argc > 1 ? atof(argv[1]) : 8.0;
    const int    sync_every = argc > 2 ? atoi(argv[2]) : 100;
    int          n          = 0;
    CHECK(hipGetDeviceCount(&n));
    std::vector<hipStream_t>          st(n);
    std::vector<unsigned long long*>  cnt(n);
    std::vector<unsigned long long>   launched(n, 0);
    std::vector<unsigned long long>   failed(n, 0);
    for(int g = 0; g < n; ++g)
    {
        CHECK(hipSetDevice(g));
        CHECK(hipStreamCreateWithFlags(&st[g], hipStreamNonBlocking));
        CHECK(hipMalloc(&cnt[g], sizeof(unsigned long long)));
        CHECK(hipMemset(cnt[g], 0, sizeof(unsigned long long)));
        CHECK(hipDeviceSynchronize());
    }
    printf("START gpus=%d seconds=%.1f\n", n, secs);
    fflush(stdout);
    const auto t0 = std::chrono::steady_clock::now();
    long       rounds = 0;
    while(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < secs)
    {
        for(int g = 0; g < n; ++g)
        {
            CHECK(hipSetDevice(g));
            hipLaunchKernelGGL(inc, dim3(1), dim3(64), 0, st[g], cnt[g]);
            const hipError_t le = hipGetLastError();
            if(le == hipSuccess)
                ++launched[g];
            else if(failed[g]++ == 0)
            {
                printf("LAUNCH_ERROR gpu=%d error=%s\n", g, hipGetErrorString(le));
                fflush(stdout);
            }
        }
        if(++rounds % sync_every == 0)
        {
            for(int g = 0; g < n; ++g)
            {
                CHECK(hipSetDevice(g));
                CHECK(hipStreamSynchronize(st[g]));
            }
            if(rounds % (sync_every * 100) == 0)
            {
                printf("PROGRESS rounds=%ld t=%.1f\n", rounds,
                       std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                fflush(stdout);
            }
        }
    }
    unsigned long long tot = 0, lost = 0, nfail = 0, extra = 0, idle = n == 0 ? 1 : 0;
    for(int g = 0; g < n; ++g)
    {
        CHECK(hipSetDevice(g));
        CHECK(hipStreamSynchronize(st[g]));
        unsigned long long ran = 0;
        CHECK(hipMemcpy(&ran, cnt[g], sizeof(ran), hipMemcpyDeviceToHost));
        printf("GPU %d launched=%llu ran=%llu lost=%lld failed=%llu\n", g, launched[g], ran,
               (long long) (launched[g] - ran), failed[g]);
        tot += launched[g];
        lost += launched[g] > ran ? launched[g] - ran : 0;
        extra += ran > launched[g] ? ran - launched[g] : 0;
        idle += launched[g] == 0 && failed[g] == 0 ? 1 : 0;
        nfail += failed[g];
        CHECK(hipFree(cnt[g]));
        CHECK(hipStreamDestroy(st[g]));
    }
    const bool ok = lost == 0 && nfail == 0 && extra == 0 && idle == 0;
    printf("DONE launched=%llu lost=%llu failed=%llu ok=%d extra=%llu idle_gpus=%llu\n", tot, lost, nfail, ok ? 1 : 0,
           extra, idle);
    if(lost > 0) return 1;
    if(nfail > 0) return 3;
    return ok ? 0 : 4;
}

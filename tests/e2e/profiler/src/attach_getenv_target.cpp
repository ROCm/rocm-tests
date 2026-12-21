// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Attach target with a thread that reads environment variables while rocprofv3 attaches.
//
//   PROFILER_TEST_ATTACH_GATE=<file> ROCP_TOOL_ATTACH=1 attach_getenv_target [getenv|none]
//
// Starts the GPU runtime, then with "getenv" (default) starts a thread that calls getenv() of HOME, PATH, TMPDIR and
// HSA_XNACK in a loop (no HIP calls; HIP and ROCr read the environment the same way, for example on every
// hipModuleLoad); "none" starts no thread. Prints "GATE pid=<pid>" and waits for the harness to attach (attach_gate.h),
// launches 10 kernels that count themselves on the GPU, prints "DETACH pid=<pid>" and waits for the detach, stops the
// thread and prints "RESULT ok=<1|0> getenv_cycles=<n> counted=<n>". Exits 0 when all 10 kernels ran. A failing HIP
// call stops and joins the thread, prints "RESULT ok=0 error=<call>:<message>" and exits 2.
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unistd.h>

#include "attach_gate.h"

static std::atomic<int>  g_stop{0};
static std::atomic<long> g_cycles{0};
static std::thread       g_thread;

static void stop_getenv_thread()
{
    g_stop = 1;
    if(g_thread.joinable()) g_thread.join();
}

#define CHECK(x)                                                                                                       \
    do                                                                                                                 \
    {                                                                                                                  \
        hipError_t e_ = (x);                                                                                           \
        if(e_ != hipSuccess)                                                                                           \
        {                                                                                                              \
            stop_getenv_thread();                                                                                      \
            printf("RESULT ok=0 error=%s:%s\n", #x, hipGetErrorString(e_));                                            \
            fflush(stdout);                                                                                            \
            return 2;                                                                                                  \
        }                                                                                                              \
    } while(0)

__global__ void k_count(unsigned* c)
{
    if(threadIdx.x == 0) atomicAdd(c, 1u);
}

static void getenv_loop()
{
    const char*   names[] = {"HOME", "PATH", "TMPDIR", "HSA_XNACK"};
    unsigned long n       = 0;
    while(!g_stop)
    {
        for(const char* name : names)
            n += getenv(name) != nullptr;
        ++g_cycles;
    }
    if(n == 1) printf(" ");  // keep the loop from being optimized away
}

int main(int argc, char** argv)
{
    bool      loop = argc < 2 || strcmp(argv[1], "none") != 0;
    unsigned* c    = nullptr;
    CHECK(hipSetDevice(0));
    CHECK(hipMalloc(&c, sizeof(unsigned)));
    CHECK(hipMemset(c, 0, sizeof(unsigned)));
    CHECK(hipDeviceSynchronize());
    if(loop)
    {
        g_thread = std::thread(getenv_loop);
        while(g_cycles < 1000)
            usleep(1000);
    }
    test_attach_gate();
    for(int i = 0; i < 10; ++i)
    {
        hipLaunchKernelGGL(k_count, dim3(1), dim3(64), 0, 0, c);
        CHECK(hipGetLastError());
    }
    CHECK(hipDeviceSynchronize());
    test_detach_gate();
    stop_getenv_thread();
    unsigned k = 0;
    CHECK(hipMemcpy(&k, c, sizeof(unsigned), hipMemcpyDeviceToHost));
    CHECK(hipFree(c));
    printf("RESULT ok=%d getenv_cycles=%ld counted=%u\n", k == 10, g_cycles.load(), k);
    fflush(stdout);
    return k == 10 ? 0 : 1;
}

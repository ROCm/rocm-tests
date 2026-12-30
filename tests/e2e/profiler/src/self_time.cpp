// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Self-timed victim for queue-preemption stall measurements: the same kernel shape as pmc_fixed mode a (304 blocks x 256 threads, fixed arithmetic),
// timed on the GPU itself, so no profiler or tool library is involved.
//   self_time <dispatches> <iters>
// Each block writes the GPU wall clock (wall_clock64) at its start and end into the slot of its dispatch
// (atomicMin of starts, atomicMax of ends). Dispatch duration = last end - first start. A dispatch whose waves were
// preempted (saved and restored) shows the time it spent off the GPU.
// Prints: SELF dispatches=<n> median_us=<> p99_us=<> max_us=<> over_2x_median=<n>, or HIPFAIL and exit 3.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
#include <vector>

#define CHECK(step, call)                                                                          \
    do                                                                                             \
    {                                                                                              \
        hipError_t e_ = (call);                                                                    \
        if(e_ != hipSuccess)                                                                       \
        {                                                                                          \
            printf("HIPFAIL step=%s error=%s\n", step, hipGetErrorName(e_));                       \
            fflush(stdout);                                                                        \
            exit(3);                                                                               \
        }                                                                                          \
    } while(0)

constexpr int BLOCKS  = 304;
constexpr int THREADS = 256;

__global__ void timed_waves(unsigned long long* start, unsigned long long* end, long idx, float* out, int iters)
{
    if(threadIdx.x == 0) atomicMin(&start[idx], wall_clock64());
    float x = threadIdx.x * 1e-3f;
    for(int i = 0; i < iters; ++i)
        x = x * 1.000001f + 1e-7f;
    if(x == -1.f) out[blockIdx.x] = x;
    __syncthreads();
    if(threadIdx.x == 0) atomicMax(&end[idx], wall_clock64());
}

int main(int argc, char** argv)
{
    if(argc < 3) return 2;
    const long n     = atol(argv[1]);
    const int  iters = atoi(argv[2]);
    int        khz   = 0;
    CHECK("hipDeviceGetAttribute", hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
    unsigned long long *start = nullptr, *end = nullptr;
    float*              out   = nullptr;
    hipStream_t         s;
    CHECK("hipMalloc", hipMalloc(&start, n * sizeof(unsigned long long)));
    CHECK("hipMalloc", hipMalloc(&end, n * sizeof(unsigned long long)));
    CHECK("hipMalloc", hipMalloc(&out, BLOCKS * sizeof(float)));
    CHECK("hipMemset", hipMemset(start, 0xFF, n * sizeof(unsigned long long)));
    CHECK("hipMemset", hipMemset(end, 0, n * sizeof(unsigned long long)));
    CHECK("hipStreamCreate", hipStreamCreate(&s));
    CHECK("hipDeviceSynchronize", hipDeviceSynchronize());
    printf("READY pid=%d\n", getpid());
    fflush(stdout);
    for(long i = 0; i < n; ++i)
    {
        hipLaunchKernelGGL(timed_waves, dim3(BLOCKS), dim3(THREADS), 0, s, start, end, i, out, iters);
        CHECK("hipLaunchKernelGGL", hipGetLastError());
    }
    CHECK("hipStreamSynchronize", hipStreamSynchronize(s));
    std::vector<unsigned long long> hs(n), he(n);
    CHECK("hipMemcpy", hipMemcpy(hs.data(), start, n * sizeof(unsigned long long), hipMemcpyDeviceToHost));
    CHECK("hipMemcpy", hipMemcpy(he.data(), end, n * sizeof(unsigned long long), hipMemcpyDeviceToHost));
    CHECK("hipStreamDestroy", hipStreamDestroy(s));
    CHECK("hipFree", hipFree(start));
    CHECK("hipFree", hipFree(end));
    CHECK("hipFree", hipFree(out));
    std::vector<double> us(n);
    for(long i = 0; i < n; ++i)
    {
        if(he[i] == 0 || hs[i] == ~0ULL || he[i] < hs[i])
        {
            printf("BADSLOT dispatch=%ld\n", i);
            return 3;
        }
        us[i] = double(he[i] - hs[i]) * 1000.0 / khz;
    }
    std::vector<double> srt = us;
    std::sort(srt.begin(), srt.end());
    double med  = srt[n / 2];
    long   over = std::count_if(us.begin(), us.end(), [med](double v) { return v > 2 * med; });
    printf("SELF dispatches=%ld wall_clock_khz=%d median_us=%.0f p99_us=%.0f max_us=%.0f over_2x_median=%ld\n", n, khz,
           med, srt[size_t(n * 0.99)], srt[n - 1], over);
    fflush(stdout);
    return 0;
}

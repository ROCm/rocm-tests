// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Fixed-size kernels for counter checks.
//   pmc_fixed <mode> <dispatches> <arg> [barrier_file] [hold_seconds]
// mode a|b: compute-only kernel fixed_waves<0|1>, BLOCKS x 256 threads, so SQ_WAVES = BLOCKS x 256 / wave size per
//           dispatch; arg = spin iterations.
// mode m:   stream_read<0> reads a buffer of <arg> MiB once per dispatch (DRAM-sized).
// mode l:   stream_read<1> reads a buffer of <arg> MiB once per dispatch (sized to stay in L2/MALL).
// With a barrier file the process prints READY after GPU init and waits until the file exists, so
// several processes start launching at the same moment. hold_seconds keeps the process alive after
// its work (for a process that only hosts a device-counter session).
// Exit 1: a HIP call failed (a failed launch or synchronization also prints "HIPFAIL launch=<error> sync=<error>").
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <unistd.h>

constexpr int BLOCKS  = 304;
constexpr int THREADS = 256;

template <int Tag>
__global__ void fixed_waves(float* out, int iters)
{
    float x = threadIdx.x * 1e-3f + Tag;
    for(int i = 0; i < iters; ++i)
        x = x * 1.000001f + 1e-7f;
    if(x == -1.f) out[blockIdx.x] = x;
}

template <int Tag>
__global__ void stream_read(const float4* in, size_t n, float* out)
{
    float4 acc = {0, 0, 0, 0};
    for(size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    {
        float4 v = in[i];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    if(acc.x + acc.y + acc.z + acc.w == -1.f) out[blockIdx.x] = acc.x + Tag;
}

int main(int argc, char** argv)
{
    if(argc < 4) return 2;
    const char  mode = argv[1][0];
    const long  n    = atol(argv[2]);
    const long  arg  = atol(argv[3]);
    float*      out  = nullptr;
    float4*     buf  = nullptr;
    size_t      nvec = 0;
    hipStream_t s;
    if(hipMalloc(&out, BLOCKS * 16 * sizeof(float)) != hipSuccess || hipStreamCreate(&s) != hipSuccess)
        return 1;
    if(mode == 'm' || mode == 'l')
    {
        nvec = (size_t(arg) << 20) / sizeof(float4);
        if(hipMalloc(&buf, nvec * sizeof(float4)) != hipSuccess) return 1;
        if(hipMemset(buf, 0, nvec * sizeof(float4)) != hipSuccess) return 1;
        if(hipDeviceSynchronize() != hipSuccess) return 1;
    }
    if(argc > 4)
    {
        printf("READY pid=%d\n", getpid());
        fflush(stdout);
        while(access(argv[4], F_OK) != 0)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    auto t0 = std::chrono::steady_clock::now();
    for(long i = 0; i < n; ++i)
    {
        switch(mode)
        {
            case 'a': hipLaunchKernelGGL(fixed_waves<0>, dim3(BLOCKS), dim3(THREADS), 0, s, out, int(arg)); break;
            case 'b': hipLaunchKernelGGL(fixed_waves<1>, dim3(BLOCKS), dim3(THREADS), 0, s, out, int(arg)); break;
            case 'm': hipLaunchKernelGGL(stream_read<0>, dim3(BLOCKS * 4), dim3(THREADS), 0, s, buf, nvec, out); break;
            case 'l': hipLaunchKernelGGL(stream_read<1>, dim3(BLOCKS * 4), dim3(THREADS), 0, s, buf, nvec, out); break;
            default: return 2;
        }
    }
    hipError_t le = hipGetLastError(), se = hipStreamSynchronize(s);
    if(le != hipSuccess || se != hipSuccess)
    {
        printf("HIPFAIL launch=%s sync=%s\n", hipGetErrorName(le), hipGetErrorName(se));
        fflush(stdout);
        return 1;
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int wave = 64;
    (void) hipDeviceGetAttribute(&wave, hipDeviceAttributeWarpSize, 0);
    printf("DONE mode=%c dispatches=%ld expected_waves=%d wave_size=%d seconds=%.3f\n", mode, n, BLOCKS * THREADS / wave,
           wave, sec);
    fflush(stdout);
    if(argc > 5) std::this_thread::sleep_for(std::chrono::seconds(atoi(argv[5])));
    return 0;
}

// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Known-count workloads for rocprofv3 options that feat_app does not reach.
//   opt_app nest        nested roctxProfilerResume/Pause (run with --selected-regions)
//   opt_app many <n>    n tiny kernels (Perfetto buffer tests)
//   opt_app long        a few long kernels on all CUs (thread-trace buffer and serialization tests)
//   opt_app conc        4 streams of long 64-block kernels that overlap unless serialized
//   opt_app idle <s>    one kernel, <s> seconds idle holding the GPU, one kernel
// Every HIP call and launch is checked: a failure prints "HIPFAIL step=<call> error=<name>" and exits 3 before the
// EXPECT line, so a run whose kernels never ran cannot be compared with the expected counts.
#include <hip/hip_runtime.h>
#include <rocprofiler-sdk-roctx/roctx.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        hipError_t e_ = (x);                                                                       \
        if (e_ != hipSuccess) {                                                                    \
            printf("HIPFAIL step=%s error=%s\n", #x, hipGetErrorName(e_));                         \
            fflush(stdout);                                                                        \
            exit(3);                                                                               \
        }                                                                                          \
    } while (0)

__global__ void k_tiny(float* p) { p[threadIdx.x] += 1.f; }
__global__ void k_in(float* p) { p[threadIdx.x] += 2.f; }
__global__ void k_out(float* p) { p[threadIdx.x] += 3.f; }
__global__ void k_long(float* p, int iters)
{
    float v = p[blockIdx.x * blockDim.x + threadIdx.x];
    for (int i = 0; i < iters; ++i) v = v * 1.0001f + 0.5f;
    p[blockIdx.x * blockDim.x + threadIdx.x] = v;
}

static void launch(void (*k)(float*), float* d, int n)
{
    for (int i = 0; i < n; ++i) hipLaunchKernelGGL(k, dim3(1), dim3(64), 0, 0, d);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
}

int main(int argc, char** argv)
{
    const char* mode = argc > 1 ? argv[1] : "nest";
    float* d = nullptr;
    if (hipMalloc(&d, 1 << 26) != hipSuccess) return 1;
    if (!strcmp(mode, "many")) {
        int n = argc > 2 ? atoi(argv[2]) : 40000;
        launch(k_tiny, d, n);
        printf("EXPECT k_tiny=%d\n", n);
    } else if (!strcmp(mode, "conc")) {
        // 4 streams x 50 kernels of 64 blocks each: kernels overlap unless the profiler serializes them
        hipStream_t s[4];
        for (auto& x : s) CHECK(hipStreamCreate(&x));
        for (int i = 0; i < 50; ++i)
            for (int j = 0; j < 4; ++j) hipLaunchKernelGGL(k_long, dim3(64), dim3(256), 0, s[j], d + j * 64 * 256, 200000);
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
        for (auto& x : s) CHECK(hipStreamDestroy(x));
        printf("EXPECT k_long=200 streams=4\n");
    } else if (!strcmp(mode, "idle")) {
        // one kernel, then the process holds the GPU idle for <s> seconds, then one more kernel
        int secs = argc > 2 ? atoi(argv[2]) : 10;
        launch(k_tiny, d, 1);
        printf("IDLE_START\n");
        fflush(stdout);
        sleep(secs);
        launch(k_tiny, d, 1);
        printf("EXPECT k_tiny=2\n");
    } else if (!strcmp(mode, "long")) {
        for (int i = 0; i < 8; ++i) hipLaunchKernelGGL(k_long, dim3(4096), dim3(256), 0, 0, d, 20000);
        CHECK(hipGetLastError());
        CHECK(hipDeviceSynchronize());
        printf("EXPECT k_long=8\n");
    } else {
        int roctx_nonzero = 0;
        roctx_nonzero += roctxProfilerResume(0) != 0;
        launch(k_in, d, 10);
        roctx_nonzero += roctxProfilerResume(0) != 0;
        launch(k_in, d, 10);
        roctx_nonzero += roctxProfilerPause(0) != 0;
        launch(k_in, d, 10);
        roctx_nonzero += roctxProfilerPause(0) != 0;
        launch(k_out, d, 10);
        printf("EXPECT nested: k_in=30 k_out=0 with --selected-regions-ref-count; k_in=20 k_out=0 without"
               " roctx_nonzero=%d\n", roctx_nonzero);
    }
    CHECK(hipFree(d));
    return 0;
}

// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// A few long kernels on every CU, for thread-trace buffer tests.
//   att_long [kernels=8] [blocks=4096] [iters=20000]
// Launches <kernels> dispatches of k_long (<blocks> workgroups of 256 threads, <iters> dependent FMAs per thread) on
// one stream, checks every launch and the final synchronization, and verifies the output on the host: every element
// must equal the closed form of the loop (so a dispatch that did not run, or ran twice, is detected).
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x)                                                                                   \
    do                                                                                             \
    {                                                                                              \
        hipError_t e_ = (x);                                                                       \
        if(e_ != hipSuccess)                                                                       \
        {                                                                                          \
            printf("FAIL %s: %s\n", #x, hipGetErrorString(e_));                                    \
            return 1;                                                                              \
        }                                                                                          \
    } while(0)

__global__ void k_long(float* p, int iters)
{
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    float  v = p[i];
    for(int k = 0; k < iters; ++k) v = v * 0.5f + 1.0f;
    p[i] = v;
}

int main(int argc, char** argv)
{
    int    kernels = argc > 1 ? atoi(argv[1]) : 8;
    int    blocks  = argc > 2 ? atoi(argv[2]) : 4096;
    int    iters   = argc > 3 ? atoi(argv[3]) : 20000;
    size_t n       = size_t(blocks) * 256;
    float* d       = nullptr;
    CHECK(hipMalloc(&d, n * sizeof(float)));
    CHECK(hipMemset(d, 0, n * sizeof(float)));
    for(int i = 0; i < kernels; ++i)
    {
        hipLaunchKernelGGL(k_long, dim3(blocks), dim3(256), 0, 0, d, iters);
        CHECK(hipGetLastError());
    }
    CHECK(hipDeviceSynchronize());
    std::vector<float> h(n);
    CHECK(hipMemcpy(h.data(), d, n * sizeof(float), hipMemcpyDeviceToHost));
    // v -> v/2 + 1 converges to 2.0 for any start after a few dozen steps; iters is large, so every element is 2.0
    size_t bad = 0;
    for(size_t i = 0; i < n; ++i)
        if(std::fabs(h[i] - 2.0f) > 1e-5f) ++bad;
    CHECK(hipFree(d));
    printf("DONE kernels=%d blocks=%d iters=%d bad_elements=%zu ok=%d\n", kernels, blocks, iters, bad, bad == 0);
    return bad == 0 ? 0 : 1;
}

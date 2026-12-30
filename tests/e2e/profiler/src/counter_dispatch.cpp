// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Launches N small kernels (one 64-thread workgroup each) and waits for them.
//   counter_dispatch <N>
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CHECK(x)                                                                                   \
    do                                                                                             \
    {                                                                                              \
        hipError_t e_ = (x);                                                                       \
        if(e_ != hipSuccess)                                                                       \
        {                                                                                          \
            fprintf(stderr, "%s failed: %s\n", #x, hipGetErrorString(e_));                         \
            return 1;                                                                              \
        }                                                                                          \
    } while(0)

__global__ void
add_one(float* p)
{
    p[threadIdx.x] += 1.0f;
}

int
main(int argc, char** argv)
{
    int    n = argc > 1 ? atoi(argv[1]) : 2000;
    float* d = nullptr;
    CHECK(hipMalloc(&d, 64 * sizeof(float)));
    CHECK(hipMemset(d, 0, 64 * sizeof(float)));
    for(int i = 0; i < n; ++i)
        hipLaunchKernelGGL(add_one, dim3(1), dim3(64), 0, 0, d);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    float h = 0;
    CHECK(hipMemcpy(&h, d, sizeof(float), hipMemcpyDeviceToHost));
    printf("DONE dispatches=%d value=%.0f %s\n", n, h, h == n ? "ok" : "WRONG");
    CHECK(hipFree(d));
    return h == n ? 0 : 1;
}

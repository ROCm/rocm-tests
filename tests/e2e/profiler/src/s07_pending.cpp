// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// S-07: queue more than 256 commands without waiting (each kernel ~50 us), then synchronize once.
//   s07_pending <kernels> -> "S07 launched=<n> ms=<t> ok=<0|1> err=<error>"
// Set-up calls, the launches (hipGetLastError), the final synchronization and the release of the stream and buffer
// are checked; any failure gives ok=0, exit 1.
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>

__global__ void busy(float* p, int iters) {
    float a = threadIdx.x;
    for (int i = 0; i < iters; ++i) a = a * 1.0001f + 0.5f;
    if (a == -1.f) p[blockIdx.x] = a;
}

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 20000;
    float* d = nullptr;
    hipStream_t s = nullptr;
    hipError_t e = hipMalloc(&d, 1 << 20);
    if (e == hipSuccess) e = hipStreamCreate(&s);
    if (e != hipSuccess) {
        printf("S07 launched=0 ms=0.0 ok=0 err=%s\n", hipGetErrorString(e));
        return 1;
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) busy<<<8, 64, 0, s>>>(d, 20000);
    e = hipGetLastError();
    hipError_t se = hipStreamSynchronize(s);
    if (e == hipSuccess) e = se;
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    hipError_t de = hipStreamDestroy(s), fe = hipFree(d);
    if (e == hipSuccess) e = de != hipSuccess ? de : fe;
    printf("S07 launched=%d ms=%.1f ok=%d err=%s\n", n, ms, e == hipSuccess, hipGetErrorString(e));
    return e == hipSuccess ? 0 : 1;
}

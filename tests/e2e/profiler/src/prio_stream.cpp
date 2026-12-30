// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// A high-priority and a low-priority HIP stream, both busy for SECONDS (argv[1], default 8), so the queue priorities
// the driver gives the process's queues can be read from KFD debugfs mqds while it runs. HIP applies stream priority
// only with DEBUG_HIP_IGNORE_STREAM_PRIORITY=0.
// Prints: PRIORITY least=<l> greatest=<g> hi_stream=<p> lo_stream=<q> (HIP's range and what each stream reports),
// READY pid=<pid> once both streams have run a kernel, DONE launched=<n> at the end. A failed HIP call prints
// HIPFAIL <call>=<error> and exits 1.
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>

__global__ void spin(float* out, int iters) {
    float a = threadIdx.x * 0.001f, b = 1.0001f;
    for(int i = 0; i < iters; ++i) a = a * b + 0.0001f;
    if(a == -1.0f) out[blockIdx.x] = a;
}

static int fail(const char* what, hipError_t e) {
    printf("HIPFAIL %s=%s\n", what, hipGetErrorName(e));
    fflush(stdout);
    return 1;
}

#define TRY(call)                                                                                  \
    do {                                                                                           \
        hipError_t e_ = (call);                                                                    \
        if(e_ != hipSuccess) return fail(#call, e_);                                               \
    } while(0)

int main(int argc, char** argv) {
    const double seconds = argc > 1 ? atof(argv[1]) : 8.0;
    int least = 0, greatest = 0;
    TRY(hipDeviceGetStreamPriorityRange(&least, &greatest));
    hipStream_t hi, lo;
    TRY(hipStreamCreateWithPriority(&hi, hipStreamNonBlocking, greatest));
    TRY(hipStreamCreateWithPriority(&lo, hipStreamNonBlocking, least));
    int phi = 0, plo = 0;
    TRY(hipStreamGetPriority(hi, &phi));
    TRY(hipStreamGetPriority(lo, &plo));
    printf("PRIORITY least=%d greatest=%d hi_stream=%d lo_stream=%d\n", least, greatest, phi, plo);
    fflush(stdout);
    float* buf = nullptr;
    TRY(hipMalloc(&buf, 1 << 20));
    long launched = 0;
    bool ready = false;
    const auto t0 = std::chrono::steady_clock::now();
    while(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
        hipLaunchKernelGGL(spin, dim3(64), dim3(256), 0, lo, buf, 20000);
        hipLaunchKernelGGL(spin, dim3(64), dim3(256), 0, hi, buf, 20000);
        TRY(hipGetLastError());
        launched += 2;
        TRY(hipStreamSynchronize(hi));
        TRY(hipStreamSynchronize(lo));
        if(!ready) {
            printf("READY pid=%d\n", (int)getpid());
            fflush(stdout);
            ready = true;
        }
    }
    TRY(hipFree(buf));
    // destroyed after the last stream was created: no stream is created after one is destroyed
    TRY(hipStreamDestroy(hi));
    TRY(hipStreamDestroy(lo));
    printf("DONE launched=%ld\n", launched);
    return 0;
}

// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Two co-dependent kernels: "waiter_kernel" on stream 1 spins until a flag in device memory becomes 1 (gives up after
// <timeout_s> seconds); "setter_kernel" on stream 2, launched afterwards, sets the flag. Without kernel serialization
// both run at once and the waiter sees the flag within microseconds.
//   c08_codependent [timeout_s=10]
// Prints: RESULT waiter_saw_flag=<0|1> waiter_timed_out=<0|1> wall_ms=<x>
// Every HIP call is checked; launches are checked with hipGetLastError. The time-out is counted in GPU wall-clock ticks
// at the rate hipDeviceAttributeWallClockRate reports.
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>

#define CHECK(x)                                                                               \
    do {                                                                                       \
        hipError_t e_ = (x);                                                                   \
        if(e_ != hipSuccess) {                                                                 \
            std::fprintf(stderr, "ERROR %s: %s\n", #x, hipGetErrorString(e_));                 \
            std::exit(2);                                                                      \
        }                                                                                      \
    } while(0)

__global__ void waiter_kernel(volatile int* flag, int* result, long long timeout_ticks) {
    const long long t0 = wall_clock64();
    while(__atomic_load_n(flag, __ATOMIC_ACQUIRE) == 0) {
        if(wall_clock64() - t0 > timeout_ticks) {
            result[1] = 1;  // timed out
            return;
        }
    }
    result[0] = 1;  // saw the flag
}

__global__ void setter_kernel(int* flag) { __atomic_store_n(flag, 1, __ATOMIC_RELEASE); }

int main(int argc, char** argv) {
    const double timeout_s = argc > 1 ? std::atof(argv[1]) : 10;
    int *        flag = nullptr, *result = nullptr;
    CHECK(hipMalloc(&flag, sizeof(int)));
    CHECK(hipMalloc(&result, 2 * sizeof(int)));
    CHECK(hipMemset(flag, 0, sizeof(int)));
    CHECK(hipMemset(result, 0, 2 * sizeof(int)));
    hipStream_t s1, s2;
    CHECK(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking));
    CHECK(hipStreamCreateWithFlags(&s2, hipStreamNonBlocking));
    int khz = 0;  // wall_clock64 ticks per ms
    CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
    CHECK(hipDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    waiter_kernel<<<1, 1, 0, s1>>>(flag, result, static_cast<long long>(timeout_s * 1e3 * khz));
    CHECK(hipGetLastError());
    setter_kernel<<<1, 1, 0, s2>>>(flag);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    int h[2] = {0, 0};
    CHECK(hipMemcpy(h, result, sizeof(h), hipMemcpyDeviceToHost));
    std::printf("RESULT waiter_saw_flag=%d waiter_timed_out=%d wall_ms=%.1f\n", h[0], h[1], ms);
    CHECK(hipStreamDestroy(s1));
    CHECK(hipStreamDestroy(s2));
    CHECK(hipFree(result));
    CHECK(hipFree(flag));
    return h[0] == 1 ? 0 : 1;
}

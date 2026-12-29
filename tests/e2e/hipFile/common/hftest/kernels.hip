// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// GPU-side data pattern and load kernels for the hipFile system test suites.
//
// Every byte of every test file is a pure function of (seed, absolute file
// offset), so any buffer can be verified on the GPU without a host copy or a
// stored reference. pattern.py holds the bit-identical host implementation.

#include <hip/hip_runtime.h>
#include <stdint.h>

__device__ __host__ inline uint8_t pattern_byte(uint64_t seed, uint64_t off) {
    uint64_t w = (off >> 3) * 0x9E3779B97F4A7C15ull + seed;
    w ^= w >> 29;
    w *= 0xBF58476D1CE4E5B9ull;
    w ^= w >> 32;
    return static_cast<uint8_t>(w >> ((off & 7) * 8));
}

__global__ void fill_kernel(uint8_t* buf, uint64_t n, uint64_t file_off, uint64_t seed) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n;
         i += (uint64_t)gridDim.x * blockDim.x)
        buf[i] = pattern_byte(seed, file_off + i);
}

__global__ void verify_kernel(const uint8_t* buf, uint64_t n, uint64_t file_off, uint64_t seed,
                              unsigned long long* mismatches, unsigned long long* first_bad) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n;
         i += (uint64_t)gridDim.x * blockDim.x) {
        if (buf[i] != pattern_byte(seed, file_off + i)) {
            atomicAdd(mismatches, 1ull);
            atomicMin(first_bad, (unsigned long long)i);
        }
    }
}

__global__ void compare_kernel(const uint8_t* a, const uint8_t* b, uint64_t n,
                               unsigned long long* mismatches, unsigned long long* first_bad) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n;
         i += (uint64_t)gridDim.x * blockDim.x) {
        if (a[i] != b[i]) {
            atomicAdd(mismatches, 1ull);
            atomicMin(first_bad, (unsigned long long)i);
        }
    }
}

__global__ void fill_const_kernel(uint8_t* buf, uint64_t n, uint8_t v) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n;
         i += (uint64_t)gridDim.x * blockDim.x)
        buf[i] = v;
}

__global__ void count_not_const_kernel(const uint8_t* buf, uint64_t n, uint8_t v,
                                       unsigned long long* bad) {
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n;
         i += (uint64_t)gridDim.x * blockDim.x)
        if (buf[i] != v)
            atomicAdd(bad, 1ull);
}

// Compute load: each thread spins for roughly `cycles` clock ticks.
__global__ void busy_kernel(uint64_t cycles, float* sink) {
    uint64_t start = clock64();
    float acc = threadIdx.x;
    while ((uint64_t)(clock64() - start) < cycles)
        acc = acc * 1.000001f + 0.5f;
    if (acc == -1.0f)
        sink[threadIdx.x] = acc;
}

static const int kBlocks = 1024;
static const int kThreads = 256;

static long long run_counter_kernel(int which, const void* a, const void* b, uint64_t n,
                                    uint64_t file_off, uint64_t seed,
                                    unsigned long long* first_bad) {
    unsigned long long* d = nullptr;
    unsigned long long h[2] = {0, ~0ull};
    if (hipMalloc(&d, sizeof(h)) != hipSuccess)
        return -1;
    hipError_t e = hipMemcpy(d, h, sizeof(h), hipMemcpyHostToDevice);
    if (e == hipSuccess && n) {
        // A launch that fails leaves the counter at 0, which would read as "no mismatch".
        (void)hipGetLastError();
        if (which == 0)
            hipLaunchKernelGGL(verify_kernel, dim3(kBlocks), dim3(kThreads), 0, 0,
                               (const uint8_t*)a, n, file_off, seed, d, d + 1);
        else
            hipLaunchKernelGGL(compare_kernel, dim3(kBlocks), dim3(kThreads), 0, 0,
                               (const uint8_t*)a, (const uint8_t*)b, n, d, d + 1);
        e = hipGetLastError();
    }
    if (e == hipSuccess)
        e = hipMemcpy(h, d, sizeof(h), hipMemcpyDeviceToHost);
    (void)hipFree(d);
    if (e != hipSuccess)
        return -(long long)e;
    if (first_bad)
        *first_bad = h[1];
    return (long long)h[0];
}

extern "C" {

int hft_fill(void* buf, uint64_t n, uint64_t file_off, uint64_t seed, hipStream_t s) {
    if (n == 0)
        return 0;
    // hipGetLastError() is sticky: clear errors left by earlier calls (e.g. a hipFile fastpath
    // request that was rejected and fell back) so only this launch's status is reported.
    (void)hipGetLastError();
    hipLaunchKernelGGL(fill_kernel, dim3(kBlocks), dim3(kThreads), 0, s, (uint8_t*)buf, n, file_off,
                       seed);
    return (int)hipGetLastError();
}

int hft_fill_const(void* buf, uint64_t n, uint8_t v, hipStream_t s) {
    if (n == 0)
        return 0;
    // hipGetLastError() is sticky: clear errors left by earlier calls (e.g. a hipFile fastpath
    // request that was rejected and fell back) so only this launch's status is reported.
    (void)hipGetLastError();
    hipLaunchKernelGGL(fill_const_kernel, dim3(kBlocks), dim3(kThreads), 0, s, (uint8_t*)buf, n, v);
    return (int)hipGetLastError();
}

// Returns mismatch count (>= 0) and writes the first bad index, or a negative HIP error.
long long hft_verify(const void* buf, uint64_t n, uint64_t file_off, uint64_t seed,
                     unsigned long long* first_bad) {
    return run_counter_kernel(0, buf, nullptr, n, file_off, seed, first_bad);
}

long long hft_compare(const void* a, const void* b, uint64_t n, unsigned long long* first_bad) {
    return run_counter_kernel(1, a, b, n, 0, 0, first_bad);
}

long long hft_count_not_const(const void* buf, uint64_t n, uint8_t v) {
    unsigned long long* d = nullptr;
    unsigned long long h = 0;
    if (hipMalloc(&d, sizeof(h)) != hipSuccess)
        return -1;
    hipError_t e = hipMemcpy(d, &h, sizeof(h), hipMemcpyHostToDevice);
    if (e == hipSuccess && n) {
        (void)hipGetLastError();
        hipLaunchKernelGGL(count_not_const_kernel, dim3(kBlocks), dim3(kThreads), 0, 0,
                           (const uint8_t*)buf, n, v, d);
        e = hipGetLastError();
    }
    if (e == hipSuccess)
        e = hipMemcpy(&h, d, sizeof(h), hipMemcpyDeviceToHost);
    (void)hipFree(d);
    return e == hipSuccess ? (long long)h : -(long long)e;
}

int hft_busy(uint64_t cycles, int blocks, hipStream_t s) {
    static float* sinks[64] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64)
        return -1;
    if (!sinks[dev] && hipMalloc(&sinks[dev], kThreads * sizeof(float)) != hipSuccess)
        return -1;
    // hipGetLastError() is sticky: clear errors left by earlier calls (e.g. a hipFile fastpath
    // request that was rejected and fell back) so only this launch's status is reported.
    (void)hipGetLastError();
    hipLaunchKernelGGL(busy_kernel, dim3(blocks), dim3(kThreads), 0, s, cycles, sinks[dev]);
    return (int)hipGetLastError();
}

uint8_t hft_pattern_byte(uint64_t seed, uint64_t off) {
    return pattern_byte(seed, off);
}
}

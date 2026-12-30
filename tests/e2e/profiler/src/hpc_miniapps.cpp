// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// HPC-style mini-apps with long kernels, for overhead and kernel-duration accuracy under the profiler.
//   hpc_miniapps stencil [steps]   2D five-point Jacobi sweep on 16384 x 16384 floats, one kernel per step
//   hpc_miniapps montecarlo [steps] XSBench-like lookups: random binary searches in a 256 MiB sorted table
// Prints per run:
//   HPC app=<a> steps=<n> step_ms=<wall per step> event_ms_median=<hipEvent time per kernel> check=<value>
// Steps are launched without waiting (as a real time-stepping code does); each kernel is bracketed by its
// own pair of hipEvents, read after the last step. Wall time covers all steps after 3 warmup steps.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x)                                                                                   \
    do                                                                                             \
    {                                                                                              \
        hipError_t e_ = (x);                                                                       \
        if(e_ != hipSuccess)                                                                       \
        {                                                                                          \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(2);                                                                          \
        }                                                                                          \
    } while(0)

__global__ void jacobi(const float* __restrict__ in, float* __restrict__ out, int n)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if(x < 1 || y < 1 || x >= n - 1 || y >= n - 1) return;
    size_t i = static_cast<size_t>(y) * n + x;
    out[i] = 0.25f * (in[i - 1] + in[i + 1] + in[i - n] + in[i + n]);
}

__global__ void lookups(const float* __restrict__ table, int entries, int per_thread, unsigned seed, float* acc)
{
    unsigned s = seed ^ (blockIdx.x * blockDim.x + threadIdx.x) * 2654435761u;
    float sum = 0.f;
    for(int k = 0; k < per_thread; ++k)
    {
        s = s * 1664525u + 1013904223u;
        float key = (s >> 8) * (1.0f / 16777216.0f);
        int lo = 0, hi = entries - 1;
        while(lo < hi)
        {
            int mid = (lo + hi) >> 1;
            if(table[mid] < key) lo = mid + 1; else hi = mid;
        }
        sum += table[lo];
    }
    atomicAdd(acc, sum);
}

int main(int argc, char** argv)
{
    const char* app   = argc > 1 ? argv[1] : "stencil";
    const int   steps = argc > 2 ? std::atoi(argv[2]) : 50;
    std::vector<float> ev_ms;
    std::vector<hipEvent_t> ea(steps + 3), eb(steps + 3);
    for(auto& e : ea) CHECK(hipEventCreate(&e));
    for(auto& e : eb) CHECK(hipEventCreate(&e));
    double check = 0;
    std::chrono::steady_clock::time_point t0;
    if(std::strcmp(app, "stencil") == 0)
    {
        const int n = 16384;
        size_t bytes = size_t(n) * n * sizeof(float);
        float *u, *v;
        CHECK(hipMalloc(&u, bytes));
        CHECK(hipMalloc(&v, bytes));
        CHECK(hipMemset(u, 0, bytes));
        CHECK(hipMemset(v, 0, bytes));
        std::vector<float> row(n, 1.0f);
        CHECK(hipMemcpy(u, row.data(), n * sizeof(float), hipMemcpyHostToDevice));
        CHECK(hipMemcpy(v, row.data(), n * sizeof(float), hipMemcpyHostToDevice));
        dim3 blk(32, 8), grd((n + 31) / 32, (n + 7) / 8);
        for(int s = 0; s < steps + 3; ++s)
        {
            if(s == 3) { CHECK(hipDeviceSynchronize()); t0 = std::chrono::steady_clock::now(); }
            CHECK(hipEventRecord(ea[s], 0));
            hipLaunchKernelGGL(jacobi, grd, blk, 0, 0, u, v, n);
            CHECK(hipGetLastError());
            CHECK(hipEventRecord(eb[s], 0));
            std::swap(u, v);
        }
        float probe = 0;
        CHECK(hipMemcpy(&probe, u + size_t(2) * n + 1, sizeof(float), hipMemcpyDeviceToHost));
        check = probe;
        CHECK(hipFree(u));
        CHECK(hipFree(v));
    }
    else
    {
        const int entries = 64 << 20;  // 256 MiB of floats
        std::vector<float> h(entries);
        for(int i = 0; i < entries; ++i) h[i] = float(i) / entries;
        float *table, *acc;
        CHECK(hipMalloc(&table, size_t(entries) * sizeof(float)));
        CHECK(hipMalloc(&acc, sizeof(float)));
        CHECK(hipMemcpy(table, h.data(), size_t(entries) * sizeof(float), hipMemcpyHostToDevice));
        CHECK(hipMemset(acc, 0, sizeof(float)));
        for(int s = 0; s < steps + 3; ++s)
        {
            if(s == 3) { CHECK(hipDeviceSynchronize()); t0 = std::chrono::steady_clock::now(); }
            CHECK(hipEventRecord(ea[s], 0));
            hipLaunchKernelGGL(lookups, dim3(4096), dim3(256), 0, 0, table, entries, 64, 1234u + s, acc);
            CHECK(hipGetLastError());
            CHECK(hipEventRecord(eb[s], 0));
        }
        float h_acc = 0;
        CHECK(hipMemcpy(&h_acc, acc, sizeof(float), hipMemcpyDeviceToHost));
        check = h_acc;
        CHECK(hipFree(table));
        CHECK(hipFree(acc));
    }
    CHECK(hipDeviceSynchronize());
    double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for(int s = 3; s < steps + 3; ++s)
    {
        float ms = 0;
        CHECK(hipEventElapsedTime(&ms, ea[s], eb[s]));
        ev_ms.push_back(ms);
    }
    for(auto& e : ea) CHECK(hipEventDestroy(e));
    for(auto& e : eb) CHECK(hipEventDestroy(e));
    std::sort(ev_ms.begin(), ev_ms.end());
    std::printf("HPC app=%s steps=%d step_ms=%.4f event_ms_median=%.4f check=%.6g\n", app, steps, wall_ms / steps,
                ev_ms.empty() ? 0.0 : ev_ms[ev_ms.size() / 2], check);
    return 0;
}

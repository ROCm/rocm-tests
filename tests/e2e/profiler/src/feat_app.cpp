// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Feature-coverage workload: every tracing domain once, with known counts.
//   feat_app [scale]
// Phases (each inside a ROCTx range): compute kernels, memory copies, allocations, scratch kernels,
// a HIP graph, events, managed memory. Prints EXPECT lines with the counts a complete trace must hold.
// Every HIP call and launch is checked: a failure prints "<call> failed: <error>" on stderr and exits 1 before EXPECT.
// COPY_ENQUEUE gives the copy loop's first call and last return on CLOCK_BOOTTIME (rocprofiler-sdk's timestamp clock).
#include <hip/hip_runtime.h>
#include <rocprofiler-sdk-roctx/roctx.h>

#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <vector>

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

static long long boot_ns()
{
    timespec t{};
    clock_gettime(CLOCK_BOOTTIME, &t);
    return t.tv_sec * 1000000000LL + t.tv_nsec;
}

__global__ void k_compute(float* p, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) p[i] = p[i] * 1.0001f + 1.f;
}

__global__ void k_scratch(float* out, int idx)
{
    float arr[1024];
    for(int i = 0; i < 1024; ++i)
        arr[i] = i * (threadIdx.x + 1);
    out[blockIdx.x * blockDim.x + threadIdx.x] = arr[(idx + threadIdx.x * 7) % 1024];
}

__global__ void k_graph(float* p, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n) p[i] += 0.5f;
}

__global__ void k_managed(float* p, size_t n)
{
    for(size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        p[i] += 1.f;
}

int main(int argc, char** argv)
{
    const int scale = argc > 1 ? atoi(argv[1]) : 1;
    const int n     = 1 << 20;
    const size_t bytes = 4u << 20;
    const int n_compute = 1000 * scale, n_copy = 200 * scale, n_alloc = 100 * scale,
              n_scratch = 50 * scale, graph_nodes = 16, graph_launches = 50 * scale,
              n_events = 100 * scale, n_managed = 10 * scale;
    hipStream_t s;
    CHECK(hipStreamCreate(&s));
    float *d0 = nullptr, *d1 = nullptr, *h = nullptr;
    CHECK(hipMalloc(&d0, bytes));
    CHECK(hipMalloc(&d1, bytes));
    CHECK(hipHostMalloc(&h, bytes));

    roctxRangePush("phase_compute");
    for(int i = 0; i < n_compute; ++i)
        hipLaunchKernelGGL(k_compute, dim3(n / 256), dim3(256), 0, s, d0, n);
    CHECK(hipGetLastError());
    CHECK(hipStreamSynchronize(s));
    roctxRangePop();

    roctxRangePush("phase_copy");
    const long long copy_beg = boot_ns();
    for(int i = 0; i < n_copy; ++i)
    {
        CHECK(hipMemcpyAsync(d0, h, bytes, hipMemcpyHostToDevice, s));
        CHECK(hipMemcpyAsync(h, d0, bytes, hipMemcpyDeviceToHost, s));
        CHECK(hipMemcpyAsync(d1, d0, bytes, hipMemcpyDeviceToDevice, s));
    }
    const long long copy_end = boot_ns();
    CHECK(hipStreamSynchronize(s));
    roctxRangePop();

    roctxRangePush("phase_alloc");
    for(int i = 0; i < n_alloc; ++i)
    {
        void* p = nullptr;
        CHECK(hipMalloc(&p, 1u << 20));
        CHECK(hipFree(p));
    }
    roctxRangePop();

    roctxRangePush("phase_scratch");
    for(int i = 0; i < n_scratch; ++i)
        hipLaunchKernelGGL(k_scratch, dim3(64), dim3(256), 0, s, d1, i);
    CHECK(hipGetLastError());
    CHECK(hipStreamSynchronize(s));
    roctxRangePop();

    roctxRangePush("phase_graph");
    hipGraph_t     g;
    hipGraphExec_t ge;
    CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
    for(int i = 0; i < graph_nodes; ++i)
        hipLaunchKernelGGL(k_graph, dim3(n / 256), dim3(256), 0, s, d0, n);
    CHECK(hipGetLastError());
    CHECK(hipStreamEndCapture(s, &g));
    CHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    for(int i = 0; i < graph_launches; ++i)
        CHECK(hipGraphLaunch(ge, s));
    CHECK(hipStreamSynchronize(s));
    roctxRangePop();

    roctxRangePush("phase_events");
    hipEvent_t ev;
    CHECK(hipEventCreate(&ev));
    for(int i = 0; i < n_events; ++i)
    {
        hipLaunchKernelGGL(k_compute, dim3(1), dim3(64), 0, s, d0, 64);
        CHECK(hipGetLastError());
        CHECK(hipEventRecord(ev, s));
        CHECK(hipEventSynchronize(ev));
    }
    roctxRangePop();

    roctxRangePush("phase_managed");
    float*       m  = nullptr;
    const size_t mn = (64u << 20) / sizeof(float);
    CHECK(hipMallocManaged(&m, mn * sizeof(float)));
    for(int r = 0; r < n_managed; ++r)
    {
        for(size_t i = 0; i < mn; i += 1024)
            m[i] = float(r);
        hipLaunchKernelGGL(k_managed, dim3(1024), dim3(256), 0, s, m, mn);
        CHECK(hipGetLastError());
        CHECK(hipStreamSynchronize(s));
    }
    roctxRangePop();

    printf("EXPECT k_compute=%d k_scratch=%d k_graph=%d k_managed=%d copies=%d allocs=%d graph_launches=%d events=%d ranges=7\n",
           n_compute + n_events, n_scratch, graph_nodes * graph_launches, n_managed, 3 * n_copy, n_alloc,
           graph_launches, n_events);
    printf("COPY_ENQUEUE begin_ns=%lld end_ns=%lld\n", copy_beg, copy_end);
    CHECK(hipGraphExecDestroy(ge));
    CHECK(hipGraphDestroy(g));
    CHECK(hipFree(m));
    CHECK(hipFree(d0));
    CHECK(hipFree(d1));
    CHECK(hipHostFree(h));
    printf("DONE\n");
    return 0;
}

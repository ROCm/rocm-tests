// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Workload of the multi-GPU all-reduce hang scenario. Single-process multi-GPU RCCL all-reduce sweep (the pattern of rccl-tests all_reduce_perf -g N).
//   s06_sweep [iters_per_size] [min_bytes] [max_bytes]
// One communicator per visible GPU (ncclCommInitAll), one stream per GPU, out-of-place sum all-reduce of floats.
// For every message size (min..max, x2) it issues <iters> grouped all-reduce calls, then waits for all streams by
// polling hipStreamQuery (as all_reduce_perf does), then checks the result on every GPU: GPU g sends g+1, so every
// received element must equal n(n+1)/2. Prints one "SIZE ..." line per size and "DONE ok=<0|1>" at the end.
// Every HIP and RCCL return value is checked; a failure prints "ERROR ..." and exits 1.
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIPCHECK(x)                                                                                \
    do                                                                                             \
    {                                                                                              \
        hipError_t e_ = (x);                                                                       \
        if(e_ != hipSuccess)                                                                       \
        {                                                                                          \
            printf("ERROR %s failed: %s (line %d)\n", #x, hipGetErrorString(e_), __LINE__);        \
            fflush(stdout);                                                                        \
            exit(1);                                                                               \
        }                                                                                          \
    } while(0)
#define NCCLCHECK(x)                                                                               \
    do                                                                                             \
    {                                                                                              \
        ncclResult_t r_ = (x);                                                                     \
        if(r_ != ncclSuccess)                                                                      \
        {                                                                                          \
            printf("ERROR %s failed: %s (line %d)\n", #x, ncclGetErrorString(r_), __LINE__);       \
            fflush(stdout);                                                                        \
            exit(1);                                                                               \
        }                                                                                          \
    } while(0)

__global__ void fill(float* p, size_t n, float v)
{
    for(size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        p[i] = v;
}

static double now_s()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv)
{
    const int    iters    = argc > 1 ? atoi(argv[1]) : 400;
    const size_t min_b    = argc > 2 ? strtoull(argv[2], nullptr, 10) : (1u << 20);
    const size_t max_b    = argc > 3 ? strtoull(argv[3], nullptr, 10) : (64u << 20);
    int          n        = 0;
    HIPCHECK(hipGetDeviceCount(&n));
    if(n < 2)
    {
        printf("ERROR needs at least 2 visible GPUs, found %d\n", n);
        return 1;
    }
    const size_t             max_count = max_b / sizeof(float);
    std::vector<ncclComm_t>  comms(n);
    std::vector<hipStream_t> streams(n);
    std::vector<float*>      sendb(n), recvb(n);
    std::vector<int>         devs(n);
    for(int g = 0; g < n; ++g)
    {
        devs[g] = g;
        HIPCHECK(hipSetDevice(g));
        HIPCHECK(hipStreamCreateWithFlags(&streams[g], hipStreamNonBlocking));
        HIPCHECK(hipMalloc(&sendb[g], max_b));
        HIPCHECK(hipMalloc(&recvb[g], max_b));
        hipLaunchKernelGGL(fill, dim3(1024), dim3(256), 0, streams[g], sendb[g], max_count, float(g + 1));
        HIPCHECK(hipGetLastError());
        HIPCHECK(hipStreamSynchronize(streams[g]));
    }
    NCCLCHECK(ncclCommInitAll(comms.data(), n, devs.data()));
    printf("START gpus=%d iters=%d min_bytes=%zu max_bytes=%zu\n", n, iters, min_b, max_b);
    fflush(stdout);
    const float        want = n * (n + 1) / 2.0f;
    int                ok   = 1;
    std::vector<float> host(max_count);
    const double       t_start = now_s();
    for(size_t bytes = min_b; bytes <= max_b; bytes *= 2)
    {
        const size_t count = bytes / sizeof(float);
        const double t0    = now_s();
        for(int it = 0; it < iters; ++it)
        {
            NCCLCHECK(ncclGroupStart());
            for(int g = 0; g < n; ++g)
                NCCLCHECK(ncclAllReduce(sendb[g], recvb[g], count, ncclFloat, ncclSum, comms[g], streams[g]));
            NCCLCHECK(ncclGroupEnd());
        }
        for(int g = 0; g < n; ++g)
        {
            HIPCHECK(hipSetDevice(g));
            hipError_t q;
            while((q = hipStreamQuery(streams[g])) == hipErrorNotReady)
            {}
            HIPCHECK(q);
        }
        const double dt  = now_s() - t0;
        int          bad = 0;
        for(int g = 0; g < n; ++g)
        {
            HIPCHECK(hipSetDevice(g));
            HIPCHECK(hipMemcpy(host.data(), recvb[g], bytes, hipMemcpyDeviceToHost));
            for(size_t i = 0; i < count; i += 1021)
                if(host[i] != want) ++bad;
            if(host[count - 1] != want) ++bad;
        }
        if(bad) ok = 0;
        printf("SIZE bytes=%zu iters=%d time_s=%.3f t=%.1f algbw_GBps=%.1f wrong=%d\n", bytes, iters, dt,
               now_s() - t_start, double(bytes) * iters / dt / 1e9, bad);
        fflush(stdout);
    }
    for(int g = 0; g < n; ++g)
    {
        NCCLCHECK(ncclCommDestroy(comms[g]));
        HIPCHECK(hipSetDevice(g));
        HIPCHECK(hipFree(sendb[g]));
        HIPCHECK(hipFree(recvb[g]));
        HIPCHECK(hipStreamDestroy(streams[g]));
    }
    printf("DONE ok=%d\n", ok);
    return ok ? 0 : 1;
}

// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// RCCL workload with known counts, for --rccl-trace: one process, one communicator per visible GPU
// (ncclCommInitAll), <iters> all-reduce (sum) calls of <count> floats per GPU, grouped per iteration.
//   rccl_allreduce [iters] [count]
// GPU g contributes g+1 to every element, so every element must equal n(n+1)/2 on every GPU after each call.
// Prints "EXPECT gpus=<n> allreduce_calls=<n*iters> group_starts=<iters>" and "DONE ok=<1|0>".
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIPCHECK(x)                                                                                \
    do                                                                                             \
    {                                                                                              \
        hipError_t e_ = (x);                                                                       \
        if(e_ != hipSuccess)                                                                       \
        {                                                                                          \
            fprintf(stderr, "%s failed: %s\n", #x, hipGetErrorString(e_));                         \
            return 1;                                                                              \
        }                                                                                          \
    } while(0)
#define NCCLCHECK(x)                                                                               \
    do                                                                                             \
    {                                                                                              \
        ncclResult_t r_ = (x);                                                                     \
        if(r_ != ncclSuccess)                                                                      \
        {                                                                                          \
            fprintf(stderr, "%s failed: %s\n", #x, ncclGetErrorString(r_));                        \
            return 1;                                                                              \
        }                                                                                          \
    } while(0)

__global__ void fill(float* p, size_t n, float v)
{
    for(size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        p[i] = v;
}

int main(int argc, char** argv)
{
    const int    iters = argc > 1 ? atoi(argv[1]) : 20;
    const size_t count = argc > 2 ? strtoull(argv[2], nullptr, 10) : (1u << 20);
    int          n     = 0;
    HIPCHECK(hipGetDeviceCount(&n));
    if(n < 2)
    {
        fprintf(stderr, "needs at least 2 visible GPUs, found %d\n", n);
        return 2;
    }
    std::vector<ncclComm_t>  comms(n);
    std::vector<hipStream_t> streams(n);
    std::vector<float*>      buf(n);
    std::vector<int>         devs(n);
    for(int g = 0; g < n; ++g)
    {
        devs[g] = g;
        HIPCHECK(hipSetDevice(g));
        HIPCHECK(hipStreamCreate(&streams[g]));
        HIPCHECK(hipMalloc(&buf[g], count * sizeof(float)));
    }
    NCCLCHECK(ncclCommInitAll(comms.data(), n, devs.data()));
    const float      want = n * (n + 1) / 2.0f;
    int              ok   = 1;
    std::vector<float> host(count);
    for(int it = 0; it < iters; ++it)
    {
        for(int g = 0; g < n; ++g)
        {
            HIPCHECK(hipSetDevice(g));
            hipLaunchKernelGGL(fill, dim3(256), dim3(256), 0, streams[g], buf[g], count, float(g + 1));
            HIPCHECK(hipGetLastError());
        }
        NCCLCHECK(ncclGroupStart());
        for(int g = 0; g < n; ++g)
            NCCLCHECK(ncclAllReduce(buf[g], buf[g], count, ncclFloat, ncclSum, comms[g], streams[g]));
        NCCLCHECK(ncclGroupEnd());
        for(int g = 0; g < n; ++g)
        {
            HIPCHECK(hipSetDevice(g));
            HIPCHECK(hipStreamSynchronize(streams[g]));
            if(it == iters - 1 || it == 0)
            {
                HIPCHECK(hipMemcpy(host.data(), buf[g], count * sizeof(float), hipMemcpyDeviceToHost));
                for(size_t i = 0; i < count; i += 4099)
                    if(host[i] != want) ok = 0;
            }
        }
    }
    for(int g = 0; g < n; ++g)
    {
        ncclCommDestroy(comms[g]);
        HIPCHECK(hipSetDevice(g));
        HIPCHECK(hipFree(buf[g]));
        HIPCHECK(hipStreamDestroy(streams[g]));
    }
    printf("EXPECT gpus=%d allreduce_calls=%d group_starts=%d fill_kernels=%d\n", n, n * iters, iters, n * iters);
    printf("DONE ok=%d\n", ok);
    return ok ? 0 : 1;
}

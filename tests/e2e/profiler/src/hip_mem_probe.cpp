// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Prints device memory info and tries a few allocation types; used to check a ROCm install on a node.
// Every HIP call's result is printed as "<call>=<result>" (the device properties only when they were read) and every
// allocation is released; the exit status is 1 when any call failed.
#include <hip/hip_runtime.h>
#include <cstdio>

static int g_failed = 0;

static const char* res(hipError_t e)
{
    g_failed += e != hipSuccess;
    return hipGetErrorString(e);
}

int main()
{
    int             dev = 0;
    hipDeviceProp_t p;
    hipError_t      pe = hipGetDeviceProperties(&p, dev);
    printf("getDeviceProperties=%s\n", res(pe));
    if(pe == hipSuccess)
        printf("name=%s gcnArch=%s integrated=%d managedMemory=%d totalGlobalMem=%zu\n", p.name, p.gcnArchName,
               p.integrated, p.managedMemory, p.totalGlobalMem);
    size_t freeb = 0, total = 0;
    printf("memGetInfo=%s free=%zu total=%zu\n", res(hipMemGetInfo(&freeb, &total)), freeb, total);
    for(size_t sz : {size_t(4096), size_t(1) << 20, size_t(1) << 30})
    {
        void*      d = nullptr;
        hipError_t e = hipMalloc(&d, sz);
        hipError_t m = e == hipSuccess ? hipMemset(d, 0, sz) : e;
        hipError_t s = e == hipSuccess ? hipDeviceSynchronize() : e;
        printf("hipMalloc(%zu)=%s memset=%s synchronize=%s\n", sz, res(e), m == e ? hipGetErrorString(m) : res(m),
               s == e ? hipGetErrorString(s) : res(s));
        if(e == hipSuccess) printf("hipFree(%zu)=%s\n", sz, res(hipFree(d)));
        void* h = nullptr;
        e       = hipHostMalloc(&h, sz);
        printf("hipHostMalloc(%zu)=%s\n", sz, res(e));
        if(e == hipSuccess) printf("hipHostFree(%zu)=%s\n", sz, res(hipHostFree(h)));
    }
    return g_failed ? 1 : 0;
}

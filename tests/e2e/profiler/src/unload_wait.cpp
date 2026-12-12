// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// hipModuleUnload while a kernel from another module is running and waits for the host.
//   unload_wait <module.hsaco> [kernel_wait_s]
// Stream 1 runs a kernel that spins until a flag in host memory is 1 (system-scope atomics). The host loads a module,
// runs its kernel on stream 2, unloads the module, and only then sets the flag. Nothing in the program makes the
// unload depend on stream 1, so the unload should return at once and the spinning kernel should see the flag.
// The spinning kernel gives up after kernel_wait_s seconds (default 20; 0 = wait forever). Prints
//   RESULT ok=<1|0> unload_ms=<time hipModuleUnload took> kernel_saw_flag=<1|0> kernel_timed_out=<1|0>
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

#define CHECK(x)                                                                                   \
    do                                                                                             \
    {                                                                                              \
        hipError_t e_ = (x);                                                                       \
        if(e_ != hipSuccess)                                                                       \
        {                                                                                          \
            printf("ERROR %s: %s\n", #x, hipGetErrorString(e_));                                   \
            return 2;                                                                              \
        }                                                                                          \
    } while(0)

__global__ void spin_until_flag(int* flag, unsigned long long timeout_ticks, int* result)
{
    unsigned long long t0 = wall_clock64();
    while(__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 1)
        if(timeout_ticks && wall_clock64() - t0 > timeout_ticks)
        {
            __hip_atomic_store(result, 2, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            return;
        }
    __hip_atomic_store(result, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

static double now_s()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        printf("usage: %s <module.hsaco> [kernel_wait_s]\n", argv[0]);
        return 2;
    }
    double wait_s = argc > 2 ? atof(argv[2]) : 20.0;
    int    rate_khz = 0;
    CHECK(hipDeviceGetAttribute(&rate_khz, hipDeviceAttributeWallClockRate, 0));
    unsigned long long timeout_ticks = (unsigned long long) (wait_s * rate_khz * 1000.0);

    int *flag, *result;
    CHECK(hipHostMalloc(&flag, sizeof(int), hipHostMallocCoherent));
    CHECK(hipHostMalloc(&result, sizeof(int), hipHostMallocCoherent));
    unsigned* counter;
    CHECK(hipMalloc(&counter, sizeof(unsigned)));
    CHECK(hipMemset(counter, 0, sizeof(unsigned)));
    *flag = 0, *result = 0;

    hipStream_t s1, s2;
    CHECK(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking));
    CHECK(hipStreamCreateWithFlags(&s2, hipStreamNonBlocking));

    hipModule_t   mod;
    hipFunction_t fn;
    CHECK(hipModuleLoad(&mod, argv[1]));
    CHECK(hipModuleGetFunction(&fn, mod, "module_kernel"));

    hipLaunchKernelGGL(spin_until_flag, dim3(1), dim3(64), 0, s1, flag, timeout_ticks, result);
    CHECK(hipGetLastError());
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    void* args[] = {&counter};
    CHECK(hipModuleLaunchKernel(fn, 1, 1, 1, 64, 1, 1, 0, s2, args, nullptr));
    CHECK(hipStreamSynchronize(s2));
    printf("STEP module kernel done, unloading\n");
    fflush(stdout);

    double t0 = now_s();
    CHECK(hipModuleUnload(mod));
    double unload_ms = 1e3 * (now_s() - t0);
    printf("STEP unload returned after %.1f ms, setting the flag\n", unload_ms);
    fflush(stdout);

    __atomic_store_n(flag, 1, __ATOMIC_RELEASE);
    CHECK(hipStreamSynchronize(s1));
    int saw = *result == 1, timed_out = *result == 2;
    printf("RESULT ok=%d unload_ms=%.1f kernel_saw_flag=%d kernel_timed_out=%d\n", saw && unload_ms < 1000.0, unload_ms,
           saw, timed_out);
    return saw ? 0 : 1;
}

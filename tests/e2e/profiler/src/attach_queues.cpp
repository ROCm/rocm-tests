// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Where kernels run relative to a live attach: queues that exist at attach time vs queues created after it.
//
//   attach_queues <variant>
//
// Every variant launches 50 counted kernels (k_count, atomicAdd) after the attach gate (PROFILER_TEST_ATTACH_GATE,
// attach_gate.h), synchronizes, prints "CASE <variant> ok=<1|0> launched=50 counted=<n>", then waits at the detach
// gate. Variants:
//   null_prior_work   hipMemset before the gate, then the null stream (its queue exists at attach)
//   stream_before     a stream created and used before the gate
//   stream_after      a stream created after the gate
//   nonblocking_after a non-blocking stream created after the gate
//   null_no_prior     no GPU work before the gate; the null stream's queue is created after it
#include <hip/hip_runtime.h>

#include "attach_gate.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#define CHECK(x)                                                                                   \
    do                                                                                             \
    {                                                                                              \
        hipError_t e_ = (x);                                                                       \
        if(e_ != hipSuccess)                                                                       \
        {                                                                                          \
            printf("CASE %s ok=0 error=%s:%s\n", variant, #x, hipGetErrorString(e_));              \
            return 2;                                                                              \
        }                                                                                          \
    } while(0)

__global__ void k_count(unsigned* c)
{
    if(threadIdx.x == 0) atomicAdd(c, 1u);
}

int main(int argc, char** argv)
{
    const char* variant = argc > 1 ? argv[1] : "stream_after";
    std::string v       = variant;
    unsigned*   c       = nullptr;
    hipStream_t s       = nullptr;
    CHECK(hipSetDevice(0));
    CHECK(hipMalloc(&c, sizeof(unsigned)));
    if(v == "null_no_prior")
    {
        int khz = 0;  // runtime up (attach thread exists), but no queue yet
        CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
    }
    else
    {
        CHECK(hipMemset(c, 0, sizeof(unsigned)));
        CHECK(hipDeviceSynchronize());
    }
    if(v == "stream_before")
    {
        CHECK(hipStreamCreate(&s));
        CHECK(hipMemsetAsync(c, 0, sizeof(unsigned), s));
        CHECK(hipStreamSynchronize(s));
    }
    test_attach_gate();
    if(v == "null_no_prior") CHECK(hipMemset(c, 0, sizeof(unsigned)));
    if(v == "stream_after") CHECK(hipStreamCreate(&s));
    if(v == "nonblocking_after") CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    for(int i = 0; i < 50; ++i)
        hipLaunchKernelGGL(k_count, dim3(1), dim3(64), 0, s, c);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    unsigned h = 0;
    CHECK(hipMemcpy(&h, c, sizeof(unsigned), hipMemcpyDeviceToHost));
    printf("CASE %s ok=%d launched=50 counted=%u\n", variant, h == 50, h);
    fflush(stdout);
    test_detach_gate();
    return h == 50 ? 0 : 1;
}

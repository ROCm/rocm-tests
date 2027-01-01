// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Kernel printf workload. Thread 0 of every workgroup prints one unique line,
// "HC launch=<l> wg=<w>", so a run prints exactly <launches> x <workgroups> lines.
//
// Usage: hostcall_printf <workgroups> <launches>

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <unistd.h>

__global__ void hostcall_kernel(int launch) {
    if (threadIdx.x == 0) {
        printf("HC launch=%d wg=%u\n", launch, blockIdx.x);  // HC_PRINTF_LINE
    }
}

int main(int argc, char** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <workgroups> <launches>\n", argv[0]);
        return 2;
    }
    const int workgroups = atoi(argv[1]);
    const int launches = atoi(argv[2]);
    if (workgroups < 1 || workgroups > 65535 || launches < 1 || launches > 1000000) {
        fprintf(stderr, "workgroups must be 1..65535 and launches 1..1000000\n");
        return 2;
    }

    // Line buffering keeps the output ordered against the ROCgdb messages
    // when stdout is a file.
    setvbuf(stdout, nullptr, _IOLBF, 0);

    char bdf[64] = {0};
    if (hipDeviceGetPCIBusId(bdf, sizeof(bdf), 0) != hipSuccess) {
        fprintf(stderr, "hipDeviceGetPCIBusId failed\n");
        return 1;
    }
    printf("HC_START pid=%d bdf=%s workgroups=%d launches=%d\n", static_cast<int>(getpid()), bdf,
           workgroups, launches);

    for (int launch = 0; launch < launches; ++launch) {
        hipLaunchKernelGGL(hostcall_kernel, dim3(workgroups), dim3(64), 0, 0, launch);
        hipError_t err = hipGetLastError();
        if (err == hipSuccess) {
            err = hipDeviceSynchronize();
        }
        if (err != hipSuccess) {
            fprintf(stderr, "kernel launch or hipDeviceSynchronize failed at launch %d: %s\n", launch,
                    hipGetErrorString(err));
            return 1;
        }
    }

    printf("HC_DONE launches=%d\n", launches);
    return 0;
}

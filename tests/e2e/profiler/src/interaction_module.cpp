// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Code object for interaction_probe's module_unload case: built with hipcc --genco, loaded with hipModuleLoad.
#include <hip/hip_runtime.h>

extern "C" __global__ void probe_module_kernel(unsigned* c)
{
    if(threadIdx.x == 0) atomicAdd(c, 1u);
}

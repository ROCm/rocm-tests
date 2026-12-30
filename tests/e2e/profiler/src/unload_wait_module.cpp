// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <hip/hip_runtime.h>

extern "C" __global__ void module_kernel(unsigned* counter) { atomicAdd(counter, 1u); }

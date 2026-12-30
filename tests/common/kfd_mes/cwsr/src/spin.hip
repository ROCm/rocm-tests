// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <hip/hip_runtime.h>
extern "C" __global__ void cwsr_resident_spin(unsigned int* running, unsigned int* stop) {
  if (threadIdx.x == 0 && blockIdx.x == 0) atomicExch(running, 1u);
  __threadfence_system();
  while (__atomic_load_n(stop, __ATOMIC_ACQUIRE) == 0u) __builtin_amdgcn_s_sleep(64);
}
extern "C" __global__ void cwsr_straggler(unsigned int* running, unsigned int* stop, unsigned int* scratch) {
  unsigned int x = scratch[threadIdx.x & 255u];
  if (threadIdx.x == 0 && blockIdx.x == 0) atomicExch(running, 1u);
  __threadfence_system();
  while (__atomic_load_n(stop, __ATOMIC_ACQUIRE) == 0u) {
    x = scratch[x & 255u] + threadIdx.x + 1u;
    scratch[threadIdx.x & 255u] = x;
  }
}
extern "C" __global__ void cwsr_context_hold(unsigned int* running, unsigned int* stop,
                                             unsigned long long* pre, unsigned long long* post,
                                             unsigned long long seed) {
  unsigned long long value = seed + threadIdx.x;
  pre[threadIdx.x] = value;
  if (threadIdx.x == 0) atomicExch(running, 1u);
  __threadfence_system();
  while (__atomic_load_n(stop, __ATOMIC_ACQUIRE) == 0u) __builtin_amdgcn_s_sleep(64);
  post[threadIdx.x] = value;
}

// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Fills the GPU: <blocks> workgroups of 256 threads (4 waves each), a long arithmetic loop, launched <n> times.
//   att_big <n> <blocks> <iters>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
__global__ void big_kernel(float* out, int iters) {
  float x = threadIdx.x * 1e-3f + blockIdx.x;
  for (int i = 0; i < iters; ++i) x = x * 1.0001f + 0.5f;
  if (x == -1.f) out[blockIdx.x] = x;
}
int main(int argc, char** argv) {
  int n = argc > 1 ? atoi(argv[1]) : 1, blocks = argc > 2 ? atoi(argv[2]) : 2432, iters = argc > 3 ? atoi(argv[3]) : 20000;
  float* out = nullptr;
  if (hipMalloc(&out, blocks * sizeof(float)) != hipSuccess) return 1;
  for (int i = 0; i < n; ++i) hipLaunchKernelGGL(big_kernel, dim3(blocks), dim3(256), 0, 0, out, iters);
  hipError_t le = hipGetLastError();
  if (le != hipSuccess) { printf("launch failed: %s\n", hipGetErrorName(le)); return 1; }
  if (hipDeviceSynchronize() != hipSuccess) return 1;
  printf("DONE launches=%d workgroups=%d\n", n, blocks);
  return 0;
}

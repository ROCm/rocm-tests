// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// A kernel that uses a computed goto. Compile-only input.
#include <hip/hip_runtime.h>

__global__ void pick(int* p) {
  static void* table[] = {&&first, &&second, &&third};
  int i = p[threadIdx.x] % 3;
  goto* table[i];
first:
  p[threadIdx.x] = 10;
  return;
second:
  p[threadIdx.x] = 20;
  return;
third:
  p[threadIdx.x] = 30;
}

int main() { return 0; }

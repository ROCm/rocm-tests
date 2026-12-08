// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <stdio.h>
#include <hip/hip_runtime.h>

int main(int argc, char **argv) {
  int LENGTH = 1024 * 1024;
  double *d_a;
  hipError_t err = hipMalloc(&d_a, LENGTH * sizeof(double));
  if (err != hipSuccess) {
    fprintf(stderr, "hipMalloc failed: %s\n", hipGetErrorString(err));
    return 1;
  }
  printf("Allocated %f MB device buffer\n",LENGTH * sizeof(double) / (1024.0 * 1024.0));
  err = hipFree(d_a);
  if (err != hipSuccess) {
    fprintf(stderr, "hipFree failed: %s\n", hipGetErrorString(err));
    return 1;
  }
  return 0;
}

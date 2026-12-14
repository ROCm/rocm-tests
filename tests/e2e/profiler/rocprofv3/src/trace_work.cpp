// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// One HIP launch that allocates, copies, and runs a kernel with a private
// array. The rocprofv3 tests in this directory trace this binary.

#include <hip/hip_runtime.h>

#include <cstdio>
#include <vector>

#define CHECK(cmd)                                                                                 \
  do {                                                                                             \
    hipError_t error = (cmd);                                                                      \
    if (error != hipSuccess) {                                                                     \
      fprintf(stderr, "error: '%s'(%d) at %s:%d\n", hipGetErrorString(error), error, __FILE__,     \
              __LINE__);                                                                           \
      return 1;                                                                                    \
    }                                                                                              \
  } while (0)

__global__ void work(float* out, int n) {
  // Volatile and larger than the register file so this spills to scratch.
  volatile float scratch[4096];
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  float acc = 0.0f;
  for (int lane = 0; lane < 4096; ++lane) {
    scratch[lane] = static_cast<float>(lane + index) * 0.001f;
  }
  for (int lane = 0; lane < 4096; ++lane) {
    acc += scratch[lane];
  }
  if (index < n) {
    out[index] = acc;
  }
}

int main() {
  const int n = 1024;
  float* device = nullptr;
  std::vector<float> host(n, 1.0f);
  CHECK(hipMalloc(&device, n * sizeof(float)));
  CHECK(hipMemcpy(device, host.data(), n * sizeof(float), hipMemcpyHostToDevice));
  work<<<4, 256>>>(device, n);
  CHECK(hipGetLastError());
  CHECK(hipMemcpy(host.data(), device, n * sizeof(float), hipMemcpyDeviceToHost));
  CHECK(hipDeviceSynchronize());
  CHECK(hipFree(device));
  printf("%f\n", host[0]);
  return 0;
}

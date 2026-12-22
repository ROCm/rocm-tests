// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Time from main() to the first completed kernel (includes HSA init and, under a profiler,
// SDK init and its 4096-signal pool).
//   hyp_startup -> "STARTUP first_kernel_ms=<ms>"
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  std::printf("HIPFAIL %s: %s\n", #x, hipGetErrorName(e_)); std::exit(1); } } while (0)

__global__ void k() {}

int main() {
  auto t0 = std::chrono::steady_clock::now();
  hipLaunchKernelGGL(k, dim3(1), dim3(1), 0, 0);
  CHECK(hipGetLastError());
  CHECK(hipDeviceSynchronize());
  std::printf("STARTUP first_kernel_ms=%.1f\n",
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  return 0;
}

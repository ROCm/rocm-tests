// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// On the legacy queue path, does HIP's own kernel timing (events bound to the kernel's
// completion signal via hipExtLaunchKernelGGL) measure the SDK's trailing barrier instead?
//   hyp_ext_event_timing -> 5 lines "<ms> ms" for a ~50 ms kernel
#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  std::printf("HIPFAIL %s: %s\n", #x, hipGetErrorName(e_)); std::exit(1); } } while (0)

__global__ void spin_ticks(long long ticks) {
  long long t0 = wall_clock64();
  while (wall_clock64() - t0 < ticks) {}
}

int main() {
  int khz = 0;
  CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
  hipEvent_t a, b;
  CHECK(hipEventCreate(&a));
  CHECK(hipEventCreate(&b));
  for (int i = 0; i < 5; ++i) {
    hipExtLaunchKernelGGL(spin_ticks, dim3(1), dim3(64), 0, 0, a, b, 0, 50LL * khz);
    CHECK(hipGetLastError());
    CHECK(hipEventSynchronize(b));
    float ms = 0;
    CHECK(hipEventElapsedTime(&ms, a, b));
    std::printf("%.3f ms\n", ms);
  }
  CHECK(hipEventDestroy(a));
  CHECK(hipEventDestroy(b));
  return 0;
}

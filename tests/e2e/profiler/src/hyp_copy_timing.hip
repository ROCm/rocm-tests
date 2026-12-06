// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Does a HIP-timed SDMA copy switch off ROCr copy profiling (memory-copy records lost),
// and does --memory-copy-trace change HIP's own copy timing?
//   hyp_copy_timing   -> prints "timed copy <ms> ms"; expect 21 copies in the memory-copy trace
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  std::printf("HIPFAIL %s: %s\n", #x, hipGetErrorName(e_)); std::exit(1); } } while (0)

int main() {
  size_t n = 1 << 20;
  void *d, *h;
  CHECK(hipMalloc(&d, n));
  CHECK(hipHostMalloc(&h, n));
  hipStream_t s;
  CHECK(hipStreamCreate(&s));
  hipEvent_t a, b;
  CHECK(hipEventCreate(&a));
  CHECK(hipEventCreate(&b));
  for (int i = 0; i < 10; ++i) CHECK(hipMemcpyAsync(d, h, n, hipMemcpyHostToDevice, s));
  CHECK(hipStreamSynchronize(s));
  CHECK(hipEventRecord(a, s));
  CHECK(hipMemcpyAsync(d, h, n, hipMemcpyHostToDevice, s));
  CHECK(hipEventRecord(b, s));
  CHECK(hipEventSynchronize(b));
  float ms = 0;
  CHECK(hipEventElapsedTime(&ms, a, b));
  std::printf("timed copy %.3f ms\n", ms);
  for (int i = 0; i < 10; ++i) CHECK(hipMemcpyAsync(d, h, n, hipMemcpyHostToDevice, s));
  CHECK(hipStreamSynchronize(s));
  CHECK(hipEventDestroy(a));
  CHECK(hipEventDestroy(b));
  CHECK(hipStreamDestroy(s));
  CHECK(hipHostFree(h));
  CHECK(hipFree(d));
  return 0;
}

// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Compute-heavy kernel for the roofline stable-frame test. A long FMA chain on
// a tiny buffer, so the plotted point is not the streaming kernel's.

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CHECK(cmd)                                                             \
  do {                                                                         \
    hipError_t err_ = (cmd);                                                   \
    if (err_ != hipSuccess) {                                                  \
      std::fprintf(stderr, "HIP error %s:%d %s\n", __FILE__, __LINE__,         \
                   hipGetErrorString(err_));                                   \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

__global__ void fma_chain(float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float a = 1.0001f * static_cast<float>(i + 1);
  float b = 0.9997f;
  for (int k = 0; k < 4096; ++k) {
    a = fmaf(a, b, 0.0001f);
  }
  if (i < n) {
    out[i] = a;
  }
}

int main() {
  constexpr int n = 1 << 16;
  float* out = nullptr;
  CHECK(hipMalloc(&out, sizeof(float) * n));

  constexpr int threads = 256;
  int blocks = (n + threads - 1) / threads;
  fma_chain<<<blocks, threads>>>(out, n);
  CHECK(hipGetLastError());
  CHECK(hipDeviceSynchronize());

  float probe = 0.0f;
  CHECK(hipMemcpy(&probe, out, sizeof(probe), hipMemcpyDeviceToHost));
  std::printf("fma_chain done probe=%g\n", probe);

  CHECK(hipFree(out));
  return 0;
}

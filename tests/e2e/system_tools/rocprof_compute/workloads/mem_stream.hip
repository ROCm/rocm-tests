// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Memory-heavy kernel for the roofline stable-frame test. One streaming add,
// so arithmetic intensity stays low and the plotted point is not the compute kernel's.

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

__global__ void mem_stream(const float* in, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = in[i] + 1.0f;
  }
}

int main() {
  constexpr int n = 1 << 24;
  float* in = nullptr;
  float* out = nullptr;
  CHECK(hipMalloc(&in, sizeof(float) * n));
  CHECK(hipMalloc(&out, sizeof(float) * n));
  CHECK(hipMemset(in, 1, sizeof(float) * n));

  constexpr int threads = 256;
  int blocks = (n + threads - 1) / threads;
  mem_stream<<<blocks, threads>>>(in, out, n);
  CHECK(hipGetLastError());
  CHECK(hipDeviceSynchronize());

  float probe = 0.0f;
  CHECK(hipMemcpy(&probe, out, sizeof(probe), hipMemcpyDeviceToHost));
  std::printf("mem_stream done probe=%g\n", probe);

  CHECK(hipFree(in));
  CHECK(hipFree(out));
  return 0;
}

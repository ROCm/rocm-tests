// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Single-threaded HIP matrix-transpose loop that runs for a fixed number of seconds, so a profiler
// can attach to it, detach, and attach again while it is still launching kernels.
// Usage: attach_workload [seconds]  (default 120)

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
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

constexpr int kWidth = 256;
constexpr int kTile = 16;

__global__ void transpose(float* out, const float* in, int width) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < width && y < width) {
    out[x * width + y] = in[y * width + x];
  }
}

int main(int argc, char** argv) {
  const double seconds = argc > 1 ? atof(argv[1]) : 120.0;
  if (seconds <= 0.0) {
    fprintf(stderr, "usage: %s [seconds]\n", argv[0]);
    return 2;
  }

  const size_t count = static_cast<size_t>(kWidth) * kWidth;
  std::vector<float> host(count);
  for (size_t i = 0; i < count; ++i) {
    host[i] = static_cast<float>(i);
  }

  float* in = nullptr;
  float* out = nullptr;
  CHECK(hipMalloc(&in, count * sizeof(float)));
  CHECK(hipMalloc(&out, count * sizeof(float)));
  CHECK(hipMemcpy(in, host.data(), count * sizeof(float), hipMemcpyHostToDevice));

  const dim3 block(kTile, kTile);
  const dim3 grid(kWidth / kTile, kWidth / kTile);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);

  long launches = 0;
  while (std::chrono::steady_clock::now() < deadline) {
    transpose<<<grid, block>>>(out, in, kWidth);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    ++launches;
  }

  CHECK(hipMemcpy(host.data(), out, count * sizeof(float), hipMemcpyDeviceToHost));
  CHECK(hipFree(in));
  CHECK(hipFree(out));
  printf("launches=%ld\n", launches);
  return 0;
}

// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// A well-behaved job: launch a kernel that writes a pattern to a 16 MiB device
// buffer, synchronise, read it back and verify, repeatedly for argv[1] seconds
// (default 5). Exit 0 when every iteration matched and no API call failed.
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void pattern(uint32_t* p, size_t n, uint32_t t) {
  size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < n) p[i] = static_cast<uint32_t>(i) * 2654435761u + t;
}

int main(int argc, char** argv) {
  const int seconds = argc > 1 ? std::atoi(argv[1]) : 5;
  const size_t n = (16u << 20) / 4;
  if (hipInit(0) != hipSuccess || hipSetDevice(0) != hipSuccess) { std::printf("FAIL: init\n"); return 2; }
  uint32_t* d = nullptr;
  if (hipMalloc(&d, n * 4) != hipSuccess) { std::printf("FAIL: hipMalloc\n"); return 2; }
  std::vector<uint32_t> h(n);
  long iterations = 0, api_errors = 0, wrong = 0;
  const auto start = std::chrono::steady_clock::now();
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < seconds) {
    const uint32_t t = static_cast<uint32_t>(iterations) * 7919u + 1;
    hipLaunchKernelGGL(pattern, dim3(static_cast<unsigned>((n + 255) / 256)), dim3(256), 0, 0, d, n, t);
    hipError_t e = hipDeviceSynchronize();
    if (e == hipSuccess) e = hipMemcpy(h.data(), d, n * 4, hipMemcpyDeviceToHost);
    if (e != hipSuccess) {
      ++api_errors;
    } else {
      for (size_t i = 0; i < n; ++i) {
        if (h[i] != static_cast<uint32_t>(i) * 2654435761u + t) { ++wrong; break; }
      }
    }
    ++iterations;
  }
  std::printf("iterations=%ld api_errors=%ld wrong_data=%ld\n", iterations, api_errors, wrong);
  std::printf("%s\n", (api_errors || wrong) ? "MISMATCH" : "PASS");
  return (api_errors || wrong) ? 1 : 0;
}

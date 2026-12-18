// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// A job writes a pattern to a 64 MiB device buffer, stays idle for argv[1]
// seconds (default 14) and then reads the buffer back and launches a kernel.
// Meant to be idle across a GPU reset.
// Exit 0 when the data is intact or the calls report errors, 1 when a call
// reports success but the data is wrong.
#include <hip/hip_runtime.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

__global__ void pattern(uint32_t* p, size_t n, uint32_t t) {
  size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < n) p[i] = static_cast<uint32_t>(i) * 2654435761u + t;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const int idle = argc > 1 ? std::atoi(argv[1]) : 14;
  const size_t n = (64u << 20) / 4;
  if (hipInit(0) != hipSuccess || hipSetDevice(0) != hipSuccess) return 2;
  uint32_t* d = nullptr;
  if (hipMalloc(&d, n * 4) != hipSuccess) return 2;
  hipLaunchKernelGGL(pattern, dim3(static_cast<unsigned>(n / 256)), dim3(256), 0, 0, d, n, 7u);
  if (hipDeviceSynchronize() != hipSuccess) return 2;
  std::printf("READY\n");
  sleep(idle);
  std::vector<uint32_t> h(n, 0);
  hipError_t copy = hipMemcpy(h.data(), d, n * 4, hipMemcpyDeviceToHost);
  size_t wrong = 0;
  if (copy == hipSuccess) {
    for (size_t i = 0; i < n; ++i) {
      if (h[i] != static_cast<uint32_t>(i) * 2654435761u + 7u) ++wrong;
    }
  }
  hipLaunchKernelGGL(pattern, dim3(static_cast<unsigned>(n / 256)), dim3(256), 0, 0, d, n, 9u);
  hipError_t sync = hipDeviceSynchronize();
  std::printf("readback_status=%d wrong_words=%zu kernel_status=%d\n", copy, wrong, sync);
  const bool silent_loss = (copy == hipSuccess && wrong != 0);
  std::printf("%s\n", silent_loss ? "SILENT_DATA_LOSS" : (copy == hipSuccess ? "DATA_INTACT" : "ERRORS_REPORTED"));
  return silent_loss ? 1 : 0;
}

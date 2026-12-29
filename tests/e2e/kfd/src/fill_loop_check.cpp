// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// A well-behaved job: hipMemset a 16 MiB device buffer, read it back and verify,
// repeatedly for argv[1] seconds (default 15). Exit 0 when every iteration matched
// and no API call failed.
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
  const int seconds = argc > 1 ? std::atoi(argv[1]) : 15;
  const size_t bytes = 16u << 20;
  if (hipInit(0) != hipSuccess || hipSetDevice(0) != hipSuccess) { std::printf("FAIL: init\n"); return 2; }
  unsigned char* d = nullptr;
  if (hipMalloc(&d, bytes) != hipSuccess) { std::printf("FAIL: hipMalloc\n"); return 2; }
  std::vector<unsigned char> h(bytes);
  long iterations = 0, api_errors = 0, wrong = 0;
  const auto start = std::chrono::steady_clock::now();
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < seconds) {
    const unsigned char value = static_cast<unsigned char>(iterations * 7 + 1);
    hipError_t e = hipMemset(d, value, bytes);
    if (e == hipSuccess) e = hipDeviceSynchronize();
    if (e == hipSuccess) e = hipMemcpy(h.data(), d, bytes, hipMemcpyDeviceToHost);
    if (e != hipSuccess) {
      ++api_errors;
    } else {
      for (size_t i = 0; i < bytes; ++i) {
        if (h[i] != value) { ++wrong; break; }
      }
    }
    ++iterations;
  }
  std::printf("iterations=%ld api_errors=%ld wrong_data=%ld\n", iterations, api_errors, wrong);
  std::printf("%s\n", (api_errors || wrong) ? "MISMATCH" : "PASS");
  return (api_errors || wrong) ? 1 : 0;
}

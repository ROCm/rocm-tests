// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Fill a fresh device buffer with hipMemset and read it back.
// argv[1]: buffer size in MiB (default 64). Exit 0 when every byte matches.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

int main(int argc, char** argv) {
  const size_t bytes = static_cast<size_t>(argc > 1 ? std::atol(argv[1]) : 64) << 20;
  if (hipInit(0) != hipSuccess || hipSetDevice(0) != hipSuccess) { std::printf("FAIL: init\n"); return 2; }
  unsigned char* d = nullptr;
  if (hipMalloc(&d, bytes) != hipSuccess) { std::printf("FAIL: hipMalloc\n"); return 2; }
  hipError_t fill = hipMemset(d, 0x11, bytes);
  hipError_t sync = hipDeviceSynchronize();
  std::vector<unsigned char> h(bytes, 0xFF);
  hipError_t copy = hipMemcpy(h.data(), d, bytes, hipMemcpyDeviceToHost);
  if (fill != hipSuccess || sync != hipSuccess || copy != hipSuccess) {
    std::printf("FAIL: api (memset %d, sync %d, memcpy %d)\n", fill, sync, copy);
    return 2;
  }
  size_t bad = 0, first = 0;
  for (size_t i = 0; i < bytes; ++i) {
    if (h[i] != 0x11) { if (!bad) first = i; ++bad; }
  }
  if (bad) {
    std::printf("MISMATCH: %zu of %zu bytes wrong, first at byte %zu = 0x%02x\n", bad, bytes, first, h[first]);
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}

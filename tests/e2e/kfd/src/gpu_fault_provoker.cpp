// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Takes a GPU memory access fault on purpose: a kernel writes far outside its 1 MiB buffer.
// Prints "DEVICE <PCI bus id>" for HIP device 0, then "FAULTED (sync -> <hipError_t>)" when the
// runtime reports the fault or "NO_FAULT (sync -> 0)" when it does not.
// With --bdf-only it prints only the DEVICE line.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

__global__ void stray_write(uint32_t* p, size_t stride, size_t n) {
  size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < n) p[i * stride] = 0xDEADBEEFu;
}

int main(int argc, char** argv) {
  char bdf[64] = {};
  if (hipInit(0) != hipSuccess || hipSetDevice(0) != hipSuccess ||
      hipDeviceGetPCIBusId(bdf, sizeof(bdf), 0) != hipSuccess) {
    std::printf("HIP_INIT_FAILED\n");
    return 2;
  }
  std::printf("DEVICE %s\n", bdf);
  std::fflush(stdout);
  if (argc > 1 && std::strcmp(argv[1], "--bdf-only") == 0) return 0;

  uint32_t* d = nullptr;
  if (hipMalloc(&d, 1u << 20) != hipSuccess) {
    std::printf("HIP_MALLOC_FAILED\n");
    return 2;
  }
  // 1024 threads, 64 KiB apart: only the first 16 writes land inside the buffer.
  hipLaunchKernelGGL(stray_write, dim3(4), dim3(256), 0, 0, d, static_cast<size_t>(16384),
                     static_cast<size_t>(1024));
  hipError_t status = hipDeviceSynchronize();
  std::printf("%s (sync -> %d)\n", status == hipSuccess ? "NO_FAULT" : "FAULTED", static_cast<int>(status));
  std::fflush(stdout);
  return 0;
}

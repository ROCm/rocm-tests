// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

int main() {
    constexpr size_t bytes = 16ull * 1024ull * 1024ull;
    void* device = nullptr;
    hipError_t err = hipMalloc(&device, bytes);
    if (err != hipSuccess) {
        std::fprintf(stderr, "hipMalloc failed: %s\n", hipGetErrorString(err));
        return 1;
    }
    std::printf("Allocated %.1f MB device buffer\n", bytes / (1024.0 * 1024.0));
    err = hipFree(device);
    if (err != hipSuccess) {
        std::fprintf(stderr, "hipFree failed: %s\n", hipGetErrorString(err));
        return 1;
    }
    return 0;
}

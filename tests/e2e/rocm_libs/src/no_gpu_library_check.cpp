// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Calls one library's create (and destroy) function and prints the returned
// status. Meant to run with no visible GPU: the call must return, with any
// status, and must not end the process.
// argv[1]: hipblaslt | rocrand | hiprand
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hiprand/hiprand.h>
#include <rocrand/rocrand.h>

#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  setvbuf(stdout, nullptr, _IONBF, 0);
  int devices = -1;
  hipGetDeviceCount(&devices);
  std::printf("visible_devices=%d\n", devices);
  if (!std::strcmp(argv[1], "hipblaslt")) {
    hipblasLtHandle_t h = nullptr;
    hipblasStatus_t s = hipblasLtCreate(&h);
    std::printf("create_status=%d\n", s);
    if (h) std::printf("destroy_status=%d\n", hipblasLtDestroy(h));
  } else if (!std::strcmp(argv[1], "rocrand")) {
    rocrand_generator g = nullptr;
    rocrand_status s = rocrand_create_generator(&g, ROCRAND_RNG_PSEUDO_PHILOX4_32_10);
    std::printf("create_status=%d\n", s);
    if (g) std::printf("destroy_status=%d\n", rocrand_destroy_generator(g));
  } else if (!std::strcmp(argv[1], "hiprand")) {
    hiprandGenerator_t g = nullptr;
    hiprandStatus_t s = hiprandCreateGenerator(&g, HIPRAND_RNG_PSEUDO_DEFAULT);
    std::printf("create_status=%d\n", s);
    if (g) std::printf("destroy_status=%d\n", hiprandDestroyGenerator(g));
  } else {
    return 2;
  }
  std::printf("RETURNED\n");
  return 0;
}

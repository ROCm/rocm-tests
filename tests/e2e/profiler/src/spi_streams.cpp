// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Same kernel (304 workgroups x 256 threads: 1,216 waves at wave size 64, 2,432 at 32) launched on several HIP streams, one stream at a time.
//   spi_streams <streams> <launches_per_stream> <spin_iters>
// Each stream gets its own kernel template instance (fixed_waves<s>), so the counter CSV tells the streams apart by
// kernel name. Streams are created once; launches alternate stream by stream with a synchronize after each block.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
  std::fprintf(stderr, "%s failed: %s\n", #x, hipGetErrorString(e)); std::exit(1); } } while (0)

template <int S>
__global__ void fixed_waves(float* out, int iters) {
  float x = threadIdx.x * 1e-3f + S;
  for (int i = 0; i < iters; ++i) x = x * 1.000001f + 1e-7f;
  if (x == -1.f) out[blockIdx.x] = x;
}

using K = void (*)(float*, int);
static const K kernels[8] = {fixed_waves<0>, fixed_waves<1>, fixed_waves<2>, fixed_waves<3>,
                             fixed_waves<4>, fixed_waves<5>, fixed_waves<6>, fixed_waves<7>};

int main(int argc, char** argv) {
  int ns = argc > 1 ? std::atoi(argv[1]) : 4;
  int n = argc > 2 ? std::atoi(argv[2]) : 200;
  int iters = argc > 3 ? std::atoi(argv[3]) : 20000;
  if (ns < 1 || ns > 8) return 2;
  float* d = nullptr;
  CHECK(hipMalloc(&d, 304 * sizeof(float)));
  std::vector<hipStream_t> st(ns);
  for (auto& s : st) CHECK(hipStreamCreate(&s));
  for (int s = 0; s < ns; ++s) {
    for (int i = 0; i < n; ++i) hipLaunchKernelGGL(kernels[s], dim3(304), dim3(256), 0, st[s], d, iters);
    CHECK(hipGetLastError());
    CHECK(hipStreamSynchronize(st[s]));
  }
  int wave = 64;
  (void) hipDeviceGetAttribute(&wave, hipDeviceAttributeWarpSize, 0);
  std::printf("DONE streams=%d launches_per_stream=%d expected_waves=%d\n", ns, n, 304 * 256 / wave);
  return 0;
}

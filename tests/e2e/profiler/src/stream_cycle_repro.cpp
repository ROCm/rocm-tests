// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Minimal reproducer: create a stream, run one kernel, wait, destroy; repeat.
// Under `rocprofv3 --sys-trace` each new stream's HSA queue is replaced by the profiler
// (legacy queue interception), which destroys the queue HIP just created.
//   ./stream_cycle_repro [cycles=200] [spin_iters=2000000] [poll=0] [destroy=1]
// poll=1 waits like CWSR test 04: hipStreamQuery every 1 ms instead of hipStreamSynchronize.
// destroy=0 keeps every stream alive until the end (each cycle still creates a new stream and queue).
#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
  std::fprintf(stderr, "%s failed: %s\n", #x, hipGetErrorString(e)); std::exit(1); } } while (0)

__global__ void spin(float* out, long iters) {
  float v = threadIdx.x;
  for (long i = 0; i < iters; ++i) v = v * 0.999f + 1.0f;
  out[blockIdx.x * blockDim.x + threadIdx.x] = v;
}

int main(int argc, char** argv) {
  int cycles = argc > 1 ? std::atoi(argv[1]) : 200;
  long iters = argc > 2 ? std::atol(argv[2]) : 2000000;
  bool poll = argc > 3 && std::atoi(argv[3]) != 0;
  bool destroy = argc <= 4 || std::atoi(argv[4]) != 0;
  const dim3 grid(1216), block(256);
  float* d = nullptr;
  CHECK(hipMalloc(&d, grid.x * block.x * sizeof(float)));
  CHECK(hipMemset(d, 0, grid.x * block.x * sizeof(float)));
  std::vector<hipStream_t> keep;
  for (int c = 0; c < cycles; ++c) {
    hipStream_t s;
    CHECK(hipStreamCreate(&s));
    auto t0 = std::chrono::steady_clock::now();
    hipLaunchKernelGGL(spin, grid, block, 0, s, d, iters);
    CHECK(hipGetLastError());
    if (poll) {
      hipError_t q;
      while ((q = hipStreamQuery(s)) == hipErrorNotReady)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      CHECK(q);
    }
    CHECK(hipStreamSynchronize(s));
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (destroy) CHECK(hipStreamDestroy(s)); else keep.push_back(s);
    std::printf("cycle %d %.1f ms\n", c, ms);
    std::fflush(stdout);
  }
  for (auto s : keep) CHECK(hipStreamDestroy(s));
  CHECK(hipFree(d));
  std::printf("DONE %d cycles\n", cycles);
  return 0;
}

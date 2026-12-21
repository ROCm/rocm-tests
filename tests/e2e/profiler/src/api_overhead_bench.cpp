// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Per-operation host cost of common HIP calls, for profiler A/B runs.
//   api_overhead_bench <op> <count> [threads]
// ops: getdevice | streamquery | launch | launch_sync | roctx | launch_mt
// Prints "BENCH op=<op> threads=<t> count=<n> ns_per_op=<x>" (median of 5 repetitions). A failed HIP call or launch
// prints "<call> failed: <error>" on stderr and exits 1 (no BENCH line).
// Streams are created once and never destroyed: creating a stream after destroying one deadlocks
// under rocprofv3's legacy queue path (a known defect).
#include <hip/hip_runtime.h>
#include <rocprofiler-sdk-roctx/roctx.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
  std::fprintf(stderr, "%s failed: %s\n", #x, hipGetErrorString(e)); std::exit(1); } } while (0)

__global__ void empty_kernel() {}

using clk = std::chrono::steady_clock;

static hipStream_t g_stream;
static std::vector<hipStream_t> g_thread_streams;

static double run_once(const char* op, long n, int threads) {
  hipStream_t s = g_stream;
  auto t0 = clk::now();
  if (!std::strcmp(op, "getdevice")) {
    int d;
    for (long i = 0; i < n; ++i) CHECK(hipGetDevice(&d));
  } else if (!std::strcmp(op, "streamquery")) {
    for (long i = 0; i < n; ++i) (void)hipStreamQuery(s);
  } else if (!std::strcmp(op, "launch")) {
    for (long i = 0; i < n; ++i) hipLaunchKernelGGL(empty_kernel, dim3(1), dim3(64), 0, s);
    CHECK(hipGetLastError());
    CHECK(hipStreamSynchronize(s));
  } else if (!std::strcmp(op, "launch_sync")) {
    for (long i = 0; i < n; ++i) {
      hipLaunchKernelGGL(empty_kernel, dim3(1), dim3(64), 0, s);
      CHECK(hipGetLastError());
      CHECK(hipStreamSynchronize(s));
    }
  } else if (!std::strcmp(op, "roctx")) {
    for (long i = 0; i < n; ++i) { roctxRangePushA("bench"); roctxRangePop(); }
  } else if (!std::strcmp(op, "launch_mt")) {
    std::vector<std::thread> pool;
    std::atomic<int> ready{0};
    for (int t = 0; t < threads; ++t)
      pool.emplace_back([&, t] {
        hipStream_t ts = g_thread_streams[t];
        ready++;
        while (ready.load() < threads) {}
        for (long i = 0; i < n; ++i) hipLaunchKernelGGL(empty_kernel, dim3(1), dim3(64), 0, ts);
        CHECK(hipGetLastError());
        CHECK(hipStreamSynchronize(ts));
      });
    for (auto& th : pool) th.join();
  } else {
    std::fprintf(stderr, "unknown op %s\n", op);
    std::exit(2);
  }
  double ns = std::chrono::duration<double, std::nano>(clk::now() - t0).count();
  return ns / static_cast<double>(n);
}

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: %s <op> <count> [threads]\n", argv[0]); return 2; }
  const char* op = argv[1];
  long n = std::atol(argv[2]);
  int threads = argc > 3 ? std::atoi(argv[3]) : 1;
  CHECK(hipFree(nullptr));
  CHECK(hipStreamCreate(&g_stream));
  g_thread_streams.resize(threads);
  for (auto& ts : g_thread_streams) CHECK(hipStreamCreate(&ts));
  run_once(op, n / 10 + 1, threads);  // warm-up
  std::vector<double> reps;
  for (int r = 0; r < 5; ++r) reps.push_back(run_once(op, n, threads));
  std::sort(reps.begin(), reps.end());
  std::printf("BENCH op=%s threads=%d count=%ld ns_per_op=%.1f\n", op, threads, n, reps[2]);
  return 0;
}

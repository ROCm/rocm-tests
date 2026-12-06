// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// HIP graph tracing checks: record completeness, timing sanity and per-node cost.
//   graph_bench chain <nodes> <replays>   linear graph (stream capture) of tiny kernels `g_chain`
//   graph_bench ooo <replays>             independent nodes: node 0 = 20 ms spin `g_slow` (GPU wall clock, its rate
//                                         from hipDeviceAttributeWallClockRate),
//                                         nodes 1..63 = tiny `g_fast` (may finish before node 0)
//   graph_bench eager <nodes> <replays>   same kernels as `chain`, launched one by one (control)
// Prints "GRAPH mode=<m> nodes=<n> replays=<r> launched=<kernels> host_us_per_node=<x>".
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
  std::fprintf(stderr, "%s failed: %s\n", #x, hipGetErrorString(e)); std::exit(1); } } while (0)

__global__ void g_chain(int* p) { if (threadIdx.x == 0) atomicAdd(p, 1); }
__global__ void g_fast(int* p) { if (threadIdx.x == 0) atomicAdd(p, 1); }
__global__ void g_slow(int* p, long long ticks) {
  long long t0 = wall_clock64();
  while (wall_clock64() - t0 < ticks) {}
  if (threadIdx.x == 0) atomicAdd(p, 1);
}

int main(int argc, char** argv) {
  if (argc < 3) { std::fprintf(stderr, "usage: see header\n"); return 2; }
  const char* mode = argv[1];
  bool ooo = std::strcmp(mode, "ooo") == 0;
  int nodes = ooo ? 64 : std::atoi(argv[2]);
  int replays = std::atoi(ooo ? argv[2] : argv[3]);
  int* d;
  CHECK(hipMalloc(&d, sizeof(int)));
  CHECK(hipMemset(d, 0, sizeof(int)));
  hipStream_t s;
  CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));

  hipGraphExec_t exec = nullptr;
  hipGraph_t g = nullptr;
  if (std::strcmp(mode, "chain") == 0) {
    CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
    for (int i = 0; i < nodes; ++i) hipLaunchKernelGGL(g_chain, dim3(1), dim3(64), 0, s, d);
    CHECK(hipGetLastError());
    CHECK(hipStreamEndCapture(s, &g));
    CHECK(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0));
  } else if (ooo) {
    CHECK(hipGraphCreate(&g, 0));
    int khz = 0;  // wall_clock64 ticks per ms
    CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
    long long ns = 20LL * khz;  // 20 ms in wall-clock ticks (g_slow's argument)
    for (int i = 0; i < nodes; ++i) {
      hipKernelNodeParams kp{};
      void* args_slow[] = {&d, &ns};
      void* args_fast[] = {&d};
      kp.func = i == 0 ? reinterpret_cast<void*>(g_slow) : reinterpret_cast<void*>(g_fast);
      kp.gridDim = dim3(1);
      kp.blockDim = dim3(64);
      kp.kernelParams = i == 0 ? args_slow : args_fast;
      hipGraphNode_t n;
      CHECK(hipGraphAddKernelNode(&n, g, nullptr, 0, &kp));
    }
    CHECK(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0));
  }

  auto run = [&](int r) {
    for (int i = 0; i < r; ++i) {
      if (exec) CHECK(hipGraphLaunch(exec, s));
      else for (int k = 0; k < nodes; ++k) hipLaunchKernelGGL(g_chain, dim3(1), dim3(64), 0, s, d);
    }
    CHECK(hipGetLastError());
    CHECK(hipStreamSynchronize(s));
  };
  run(2);  // warm-up
  CHECK(hipMemsetAsync(d, 0, sizeof(int), s));
  CHECK(hipStreamSynchronize(s));
  auto t0 = std::chrono::steady_clock::now();
  run(replays);
  double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
  int count = 0;
  CHECK(hipMemcpy(&count, d, sizeof(int), hipMemcpyDeviceToHost));
  std::printf("GRAPH mode=%s nodes=%d replays=%d launched=%d device_count=%d host_us_per_node=%.3f\n",
              mode, nodes, replays, nodes * (replays + 2), count, us / (double(nodes) * replays));
  if (exec) CHECK(hipGraphExecDestroy(exec));
  if (g) CHECK(hipGraphDestroy(g));
  CHECK(hipStreamDestroy(s));
  CHECK(hipFree(d));
  return count == nodes * replays ? 0 : 1;
}

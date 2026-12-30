/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/
// SPDX-License-Identifier: MIT
#include "test_utils.h"
#include <cinttypes>
#include <cstdio>
#include <cstdint>
#include <vector>

__global__ void fma_kernel(float *a, const float *b, const float *c, int n, int iters) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float x = a[i];
  for (int k = 0; k < iters; ++k) x = fmaf(x, b[i], c[i]);
  a[i] = x;
}

static void run_streams(int n_streams, int n_elems, int iters_per_kernel, int kernels_per_stream,
                        double *out_kernels_per_sec) {
  const int threads = 256;
  const int blocks = (n_elems + threads - 1) / threads;

  std::vector<hipStream_t> streams(static_cast<size_t>(n_streams));
  for (int s = 0; s < n_streams; ++s) HIP_CHECK(hipStreamCreate(&streams[static_cast<size_t>(s)]));

  std::vector<float *> d_a(static_cast<size_t>(n_streams));
  float *d_b, *d_c;
  const size_t buf_bytes = sizeof(float) * static_cast<size_t>(n_elems);
  for (int s = 0; s < n_streams; ++s) HIP_CHECK(hipMalloc(&d_a[static_cast<size_t>(s)], buf_bytes));
  HIP_CHECK(hipMalloc(&d_b, buf_bytes));
  HIP_CHECK(hipMalloc(&d_c, buf_bytes));

  std::vector<float> h(static_cast<size_t>(n_elems), 1.0f);
  HIP_CHECK(hipMemcpy(d_b, h.data(), buf_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_c, h.data(), buf_bytes, hipMemcpyHostToDevice));
  for (int s = 0; s < n_streams; ++s)
    HIP_CHECK(hipMemcpy(d_a[static_cast<size_t>(s)], h.data(), buf_bytes, hipMemcpyHostToDevice));

  for (int s = 0; s < n_streams; ++s) {
    hipLaunchKernelGGL(fma_kernel, dim3(blocks), dim3(threads), 0, streams[static_cast<size_t>(s)],
                       d_a[static_cast<size_t>(s)], d_b, d_c, n_elems, iters_per_kernel);
  }
  for (int s = 0; s < n_streams; ++s) HIP_CHECK(hipStreamSynchronize(streams[static_cast<size_t>(s)]));

  const double t0 = now_sec();
  for (int k = 0; k < kernels_per_stream; ++k) {
    for (int s = 0; s < n_streams; ++s) {
      hipLaunchKernelGGL(fma_kernel, dim3(blocks), dim3(threads), 0, streams[static_cast<size_t>(s)],
                         d_a[static_cast<size_t>(s)], d_b, d_c, n_elems, iters_per_kernel);
    }
  }
  for (int s = 0; s < n_streams; ++s) HIP_CHECK(hipStreamSynchronize(streams[static_cast<size_t>(s)]));
  const double t1 = now_sec();

  const double total_kernels = static_cast<double>(n_streams) * kernels_per_stream;
  *out_kernels_per_sec = total_kernels / (t1 - t0);

  for (int s = 0; s < n_streams; ++s) HIP_CHECK(hipFree(d_a[static_cast<size_t>(s)]));
  HIP_CHECK(hipFree(d_b));
  HIP_CHECK(hipFree(d_c));
  for (int s = 0; s < n_streams; ++s) HIP_CHECK(hipStreamDestroy(streams[static_cast<size_t>(s)]));
}

int main(int argc, char **argv) {
  if (arg_flag(argc, argv, "--help") || arg_flag(argc, argv, "-h")) {
    std::fprintf(stderr,
                 "Usage: %s [--streams=N] [--list=1,2,4,8,16] [--kernels=K] [--iters=I] [--elems=E] "
                 "[--enforce-pass]\n",
                 argv[0]);
    print_usage_tail(argv[0]);
    return 0;
  }

  const int streams_default = arg_int(argc, argv, "--streams", 8);
  const char *list = arg_val(argc, argv, "--list", nullptr);
  const int kernels = arg_int(argc, argv, "--kernels", 32);
  const int iters = arg_int(argc, argv, "--iters", 64);
  const int elems = arg_int(argc, argv, "--elems", 1 << 20);
  const bool enforce = arg_flag(argc, argv, "--enforce-pass");

  std::vector<int> stream_counts;
  if (list) {
    const char *p = list;
    while (*p) {
      int v = std::atoi(p);
      if (v > 0) stream_counts.push_back(v);
      while (*p && *p != ',') ++p;
      if (*p == ',') ++p;
    }
  } else {
    stream_counts.push_back(streams_default);
  }

  HIP_CHECK(hipSetDevice(0));
  print_env_header("hwq_multistream_throughput_bench");

  double baseline_1 = 0;
  double kps8 = 0;
  bool have8 = false;
  for (size_t i = 0; i < stream_counts.size(); ++i) {
    const int ns = stream_counts[i];
    double kps = 0;
    run_streams(ns, elems, iters, kernels, &kps);
    std::printf("streams=%d kernels_per_stream=%d total_kernels=%" PRId64 " throughput_kernels_per_sec=%.3f\n", ns,
                kernels, static_cast<int64_t>(ns) * kernels, kps);
    if (ns == 1) baseline_1 = kps;
    if (ns == 8) {
      kps8 = kps;
      have8 = true;
    }
  }

  if (enforce) {
    if (baseline_1 <= 0) {
      double kps1 = 0;
      run_streams(1, elems, iters, kernels, &kps1);
      std::printf("streams=%d kernels_per_stream=%d total_kernels=%" PRId64 " throughput_kernels_per_sec=%.3f\n", 1,
                  kernels, static_cast<int64_t>(1) * kernels, kps1);
      baseline_1 = kps1;
    }
    if (!have8) {
      run_streams(8, elems, iters, kernels, &kps8);
      std::printf("streams=%d kernels_per_stream=%d total_kernels=%" PRId64 " throughput_kernels_per_sec=%.3f\n", 8,
                  kernels, static_cast<int64_t>(8) * kernels, kps8);
    }
    const int mode = getenv_int("DEBUG_HIP_DYNAMIC_QUEUES", 0);
    const double scale = kps8 / baseline_1;
    std::printf("scaling_8_vs_1=%.3f mode=%d\n", scale, mode);
    if (mode == 1 && scale < 1.2) {
      std::fprintf(stderr, "FAIL: mode 1 expected >=20%% throughput gain vs 1-stream baseline at 8 streams\n");
      return 1;
    }
    if (mode == 2 && scale < 1.3) {
      std::fprintf(stderr, "FAIL: mode 2 expected >=30%% throughput gain vs 1-stream baseline at 8 streams\n");
      return 1;
    }
  }

  // Launches completed. This is not evidence that more than one HW queue was
  // used. The profiled run does not pass --enforce-pass; analyze_traces.py
  // checks fma_kernel and the queue ids.
  std::printf("PASS\n");
  return 0;
}

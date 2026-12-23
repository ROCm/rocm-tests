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

// QA Scenario: Running Statistics (Cumulative Mean) using rocPRIM
// Pipeline:
//   1) inclusive_scan (cumulative sum)
//   2) custom kernel: running_mean[i] = cumsum[i] / (i+1)
//
// QA validations (pass/fail):
//   - Scan spot-checks match CPU prefix sums at selected indices
//   - Last cumsum equals total CPU sum (within tolerance)
//   - Running mean spot-checks match CPU means (within tolerance)
//   - Last running mean equals global mean (within tolerance)
//   - Invariants: cumsum is non-decreasing (inputs are positive)
//

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <vector>
#include <rocprim/rocprim.hpp>

#define HIP_CHECK(condition)                                                   \
  do {                                                                         \
    hipError_t error = (condition);                                            \
    if (error != hipSuccess) {                                                 \
      std::cerr << "HIP error: " << hipGetErrorString(error) << " ("           \
                << static_cast<int>(error) << ")"                              \
                << " at " << __FILE__ << ":" << __LINE__ << std::endl;         \
      std::exit(static_cast<int>(error));                                      \
    }                                                                          \
  } while (0)

static void fail_and_exit(const char *msg) {
  std::cerr << "❌ QA FAIL: " << msg << std::endl;
  std::exit(1);
}

// Kernel to compute running mean from cumulative sum
__global__ void compute_running_mean_kernel(const float *running_sum,
                                            float *running_mean, size_t size) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < size) {
    running_mean[idx] = running_sum[idx] / static_cast<float>(idx + 1);
  }
}

static bool nearly_equal(float a, float b, float abs_tol, float rel_tol) {
  // Reject NaN/Inf first: an infinite GPU result against a finite reference would otherwise
  // satisfy the relative check (inf <= rel_tol * inf) and report QA PASS.
  if (!std::isfinite(a) || !std::isfinite(b))
    return false;
  float diff = std::fabs(a - b);
  if (diff <= abs_tol)
    return true;
  float denom = std::max(std::fabs(a), std::fabs(b));
  return diff <= rel_tol * denom;
}

int main() {
  std::cout << "\n=== rocPRIM QA Scenario: Running Mean (CPU reference "
               "validated) ===\n\n";

  // -------------------------
  // Input: deterministic time-series data
  // -------------------------
  const size_t size = 100000;
  std::vector<float> input(size);

  // Baseline + trend + oscillation
  for (size_t i = 0; i < size; i++) {
    input[i] = 50.0f + 0.01f * static_cast<float>(i) +
               (std::sin(static_cast<float>(i) * 0.001f) * 10.0f);
  }

  std::cout << "Input: " << size << " time-series points\n";
  std::cout << "Sample input: [" << input[0] << ", " << input[1] << ", "
            << input[2] << ", ...]\n";

  // -------------------------
  // CPU reference for totals and spot checks
  // -------------------------
  double cpu_total = 0.0;
  for (float x : input)
    cpu_total += static_cast<double>(x);

  auto cpu_prefix_sum_at = [&](size_t pos) -> double {
    double s = 0.0;
    for (size_t i = 0; i <= pos; i++)
      s += static_cast<double>(input[i]);
    return s;
  };

  // -------------------------
  // GPU allocations
  // -------------------------
  float *d_input = nullptr, *d_cumsum = nullptr, *d_running_mean = nullptr;
  HIP_CHECK(hipMalloc(&d_input, size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_cumsum, size * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_running_mean, size * sizeof(float)));

  HIP_CHECK(hipMemcpy(d_input, input.data(), size * sizeof(float),
                      hipMemcpyHostToDevice));

  // -------------------------
  // Step 1: inclusive scan (cumulative sum)
  // -------------------------
  void *d_temp_scan = nullptr;
  size_t temp_scan_bytes = 0;

  HIP_CHECK(rocprim::inclusive_scan(nullptr, temp_scan_bytes, d_input, d_cumsum,
                                    size, rocprim::plus<float>(),
                                    hipStreamDefault));
  HIP_CHECK(hipMalloc(&d_temp_scan, temp_scan_bytes));

  HIP_CHECK(rocprim::inclusive_scan(d_temp_scan, temp_scan_bytes, d_input,
                                    d_cumsum, size, rocprim::plus<float>(),
                                    hipStreamDefault));
  HIP_CHECK(hipStreamSynchronize(hipStreamDefault));

  // Copy scan back (for QA checks)
  std::vector<float> cumsum(size);
  HIP_CHECK(hipMemcpy(cumsum.data(), d_cumsum, size * sizeof(float),
                      hipMemcpyDeviceToHost));

  // Invariant: since input is positive, cumsum should be non-decreasing
  for (size_t i = 1; i < size; i++) {
    if (cumsum[i] < cumsum[i - 1]) {
      fail_and_exit(
          "Cumulative sum is not non-decreasing (scan corruption suspected)");
    }
  }

  // Scan correctness checks (spot-check + last element)
  const std::vector<size_t> sample_positions = {0,   1,    2,       99,
                                                999, 9999, size - 1};

  // Tolerances: scan sums can accumulate error; use modest tolerance.
  const float scan_abs_tol = 0.5f;  // absolute tolerance
  const float scan_rel_tol = 1e-5f; // relative tolerance

  for (size_t pos : sample_positions) {
    double cpu_ps = cpu_prefix_sum_at(pos);
    float gpu_ps = cumsum[pos];

    if (!nearly_equal(static_cast<float>(cpu_ps), gpu_ps, scan_abs_tol,
                      scan_rel_tol)) {
      std::cerr << "Scan mismatch at pos=" << pos << " CPU=" << cpu_ps
                << " GPU=" << gpu_ps << "\n";
      fail_and_exit("inclusive_scan spot-check failed");
    }
  }

  // Check last element matches total
  if (!nearly_equal(static_cast<float>(cpu_total), cumsum[size - 1],
                    scan_abs_tol, scan_rel_tol)) {
    std::cerr << "Total mismatch CPU=" << cpu_total
              << " GPU=" << cumsum[size - 1] << "\n";
    fail_and_exit("inclusive_scan last element != CPU total");
  }

  // -------------------------
  // Step 2: compute running mean from cumsum
  // -------------------------
  const int threads = 256;
  const int blocks = static_cast<int>((size + threads - 1) / threads);

  hipLaunchKernelGGL(compute_running_mean_kernel, dim3(blocks), dim3(threads),
                     0, hipStreamDefault, d_cumsum, d_running_mean, size);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipStreamSynchronize(hipStreamDefault));

  std::vector<float> running_mean(size);
  HIP_CHECK(hipMemcpy(running_mean.data(), d_running_mean, size * sizeof(float),
                      hipMemcpyDeviceToHost));

  // Running mean checks (spot-check positions)
  const float mean_abs_tol = 1e-2f; // mean is smaller magnitude than sums
  const float mean_rel_tol = 1e-5f;

  for (uint64_t pos : {0ULL, 99ULL, 999ULL, 9999ULL,
                       static_cast<unsigned long long>(size - 1)}) {
    double cpu_ps = cpu_prefix_sum_at(pos);
    double cpu_mean = cpu_ps / static_cast<double>(pos + 1);

    float gpu_mean = running_mean[pos];

    if (!nearly_equal(static_cast<float>(cpu_mean), gpu_mean, mean_abs_tol,
                      mean_rel_tol)) {
      std::cerr << "Mean mismatch at pos=" << pos << " CPU=" << cpu_mean
                << " GPU=" << gpu_mean << "\n";
      fail_and_exit("running mean spot-check failed");
    }
  }

  // Invariant: last running mean equals global mean
  double cpu_global_mean = cpu_total / static_cast<double>(size);
  if (!nearly_equal(static_cast<float>(cpu_global_mean), running_mean[size - 1],
                    mean_abs_tol, mean_rel_tol)) {
    std::cerr << "Global mean mismatch CPU=" << cpu_global_mean
              << " GPU=" << running_mean[size - 1] << "\n";
    fail_and_exit("last running mean != global mean");
  }

  // -------------------------
  // PASS
  // -------------------------
  std::cout << "QA PASS: running mean pipeline matches CPU reference\n";
  std::cout << "Sample outputs:\n";
  for (uint64_t pos : {0ULL, 99ULL, 999ULL, 9999ULL,
                       static_cast<unsigned long long>(size - 1)}) {
    std::cout << "  pos " << pos << " mean=" << running_mean[pos] << "\n";
  }

  // Cleanup
  HIP_CHECK(hipFree(d_input));
  HIP_CHECK(hipFree(d_cumsum));
  HIP_CHECK(hipFree(d_running_mean));
  HIP_CHECK(hipFree(d_temp_scan));

  return 0;
}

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

// QA Scenario: ML Feature Engineering using rocPRIM
// Pipeline:
//   1) reduce(min) + reduce(max) to get feature range
//   2) normalize to [0,1] via kernel
//   3) histogram_even into N bins
//
// QA validations (pass/fail):
//   - GPU min/max match CPU min/max (tolerance)
//   - normalized values are in [0,1] (epsilon)
//   - histogram sum == num_samples (exact)
//   - GPU histogram bins match CPU histogram bins (exact)
//
// This validates correct composition of rocPRIM reduce + custom kernel +
// rocPRIM histogram.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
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

// Kernel to normalize: (x - min) / (max - min), with safe denom guard.
__global__ void normalize_kernel(const float *input, float *output, float min_v,
                                 float max_v, size_t size) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < size) {
    float denom = max_v - min_v;
    output[idx] = (denom == 0.0f) ? 0.0f : (input[idx] - min_v) / denom;
  }
}

// CPU helper: compute histogram bins for normalized values in [0,1] given bin
// count. Uses the same interval policy as histogram_even: evenly spaced
// boundaries. With upper_level slightly > 1, values==1.0 fall into last bin.
static std::vector<unsigned int>
cpu_histogram_even(const std::vector<float> &normalized, int num_bins,
                   float lower_level, float upper_level) {
  std::vector<unsigned int> h(static_cast<size_t>(num_bins), 0);

  const float range = upper_level - lower_level;
  const float bin_width = range / static_cast<float>(num_bins);

  for (float x : normalized) {
    // Clamp for safety (numerical noise)
    if (x < lower_level)
      x = lower_level;
    if (x >= upper_level)
      x = std::nextafter(upper_level, lower_level);

    int bin = static_cast<int>((x - lower_level) / bin_width);
    if (bin < 0)
      bin = 0;
    if (bin >= num_bins)
      bin = num_bins - 1;
    h[static_cast<size_t>(bin)]++;
  }
  return h;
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
  std::cout << "\n=== rocPRIM QA Scenario: ML Feature Engineering (CPU "
               "reference validated) ===\n\n";

  // -------------------------
  // Input: deterministic random features
  // -------------------------
  const size_t num_samples = 100000;
  std::vector<float> features(num_samples);

  std::mt19937 gen(42);
  std::normal_distribution<float> dis(50.0f, 15.0f);
  for (size_t i = 0; i < num_samples; i++)
    features[i] = dis(gen);

  std::cout << "Input: " << num_samples << " feature samples\n";
  std::cout << "Sample features: [" << features[0] << ", " << features[1]
            << ", " << features[2] << ", ...]\n";

  // -------------------------
  // CPU reference: min/max, normalization, histogram
  // -------------------------
  auto [min_it, max_it] = std::minmax_element(features.begin(), features.end());
  float cpu_min = *min_it;
  float cpu_max = *max_it;

  std::vector<float> cpu_norm(num_samples);
  float denom = cpu_max - cpu_min;
  for (size_t i = 0; i < num_samples; i++)
    cpu_norm[i] = (denom == 0.0f) ? 0.0f : (features[i] - cpu_min) / denom;

  // Histogram config
  const int num_bins = 10;
  const float lower_level = 0.0f;
  const float upper_level = 1.0001f;

  std::vector<unsigned int> cpu_hist =
      cpu_histogram_even(cpu_norm, num_bins, lower_level, upper_level);

  // -------------------------
  // GPU allocations
  // -------------------------
  float *d_features = nullptr, *d_normalized = nullptr;
  HIP_CHECK(hipMalloc(&d_features, num_samples * sizeof(float)));
  HIP_CHECK(hipMalloc(&d_normalized, num_samples * sizeof(float)));

  HIP_CHECK(hipMemcpy(d_features, features.data(), num_samples * sizeof(float),
                      hipMemcpyHostToDevice));

  // -------------------------
  // Step 1: GPU min/max via rocPRIM reduce
  // -------------------------
  float *d_min = nullptr, *d_max = nullptr;
  HIP_CHECK(hipMalloc(&d_min, sizeof(float)));
  HIP_CHECK(hipMalloc(&d_max, sizeof(float)));

  void *d_temp_min = nullptr;
  size_t temp_min_bytes = 0;
  HIP_CHECK(rocprim::reduce(nullptr, temp_min_bytes, d_features, d_min,
                            num_samples, rocprim::minimum<float>(),
                            hipStreamDefault));
  HIP_CHECK(hipMalloc(&d_temp_min, temp_min_bytes));
  HIP_CHECK(rocprim::reduce(d_temp_min, temp_min_bytes, d_features, d_min,
                            num_samples, rocprim::minimum<float>(),
                            hipStreamDefault));

  void *d_temp_max = nullptr;
  size_t temp_max_bytes = 0;
  HIP_CHECK(rocprim::reduce(nullptr, temp_max_bytes, d_features, d_max,
                            num_samples, rocprim::maximum<float>(),
                            hipStreamDefault));
  HIP_CHECK(hipMalloc(&d_temp_max, temp_max_bytes));
  HIP_CHECK(rocprim::reduce(d_temp_max, temp_max_bytes, d_features, d_max,
                            num_samples, rocprim::maximum<float>(),
                            hipStreamDefault));

  HIP_CHECK(hipStreamSynchronize(hipStreamDefault));

  float gpu_min = 0.0f, gpu_max = 0.0f;
  HIP_CHECK(hipMemcpy(&gpu_min, d_min, sizeof(float), hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(&gpu_max, d_max, sizeof(float), hipMemcpyDeviceToHost));

  std::cout << "CPU min/max: " << cpu_min << " / " << cpu_max << "\n";
  std::cout << "GPU min/max: " << gpu_min << " / " << gpu_max << "\n";

  // Validate min/max (tolerance)
  const float mm_abs_tol = 1e-4f;
  const float mm_rel_tol = 1e-6f;
  if (!nearly_equal(cpu_min, gpu_min, mm_abs_tol, mm_rel_tol))
    fail_and_exit("min mismatch (GPU vs CPU)");
  if (!nearly_equal(cpu_max, gpu_max, mm_abs_tol, mm_rel_tol))
    fail_and_exit("max mismatch (GPU vs CPU)");

  // -------------------------
  // Step 2: Normalize on GPU
  // -------------------------
  int threads = 256;
  int blocks = static_cast<int>((num_samples + threads - 1) / threads);

  hipLaunchKernelGGL(normalize_kernel, dim3(blocks), dim3(threads), 0,
                     hipStreamDefault, d_features, d_normalized, gpu_min,
                     gpu_max, num_samples);
  HIP_CHECK(hipGetLastError());
  HIP_CHECK(hipStreamSynchronize(hipStreamDefault));

  // Copy normalized back
  std::vector<float> gpu_norm(num_samples);
  HIP_CHECK(hipMemcpy(gpu_norm.data(), d_normalized,
                      num_samples * sizeof(float), hipMemcpyDeviceToHost));

  // Validate normalized range
  const float eps = 1e-4f;
  for (size_t i = 0; i < num_samples; i++) {
    float x = gpu_norm[i];
    if (!(x >= -eps && x <= 1.0f + eps))
      fail_and_exit("normalized value out of [0,1] range (with epsilon)");
  }

  // Validate a few spot-checks of normalization vs CPU (tolerance)
  const float norm_abs_tol = 5e-4f;
  const float norm_rel_tol = 1e-5f;
  for (uint64_t pos : {0ULL, 1ULL, 2ULL, 99ULL, 999ULL, static_cast<unsigned long long>(num_samples - 1)}) {
    float c = cpu_norm[pos];
    float g = gpu_norm[pos];
    if (!nearly_equal(c, g, norm_abs_tol, norm_rel_tol))
      fail_and_exit("normalized spot-check mismatch (GPU vs CPU)");
  }

  // -------------------------
  // Step 3: Histogram on GPU using rocPRIM
  // -------------------------
  unsigned int *d_histogram = nullptr;
  HIP_CHECK(hipMalloc(&d_histogram, num_bins * sizeof(unsigned int)));
  HIP_CHECK(hipMemset(d_histogram, 0, num_bins * sizeof(unsigned int)));

  void *d_temp_hist = nullptr;
  size_t temp_hist_bytes = 0;

  HIP_CHECK(rocprim::histogram_even(
      nullptr, temp_hist_bytes, d_normalized, num_samples, d_histogram,
      num_bins + 1, lower_level, upper_level, hipStreamDefault));
  HIP_CHECK(hipMalloc(&d_temp_hist, temp_hist_bytes));

  HIP_CHECK(rocprim::histogram_even(
      d_temp_hist, temp_hist_bytes, d_normalized, num_samples, d_histogram,
      num_bins + 1, lower_level, upper_level, hipStreamDefault));
  HIP_CHECK(hipStreamSynchronize(hipStreamDefault));

  std::vector<unsigned int> gpu_hist(num_bins);
  HIP_CHECK(hipMemcpy(gpu_hist.data(), d_histogram,
                      num_bins * sizeof(unsigned int), hipMemcpyDeviceToHost));

  // Validate histogram sum equals N
  uint64_t total_binned = 0;
  for (unsigned int c : gpu_hist)
    total_binned += c;
  if (total_binned != num_samples)
    fail_and_exit("histogram total != num_samples");

  // Validate GPU histogram matches CPU histogram exactly
  if (gpu_hist != cpu_hist) {
    std::cerr << "Histogram mismatch (bin -> CPU vs GPU):\n";
    for (int i = 0; i < num_bins; i++)
      std::cerr << "  bin " << i << ": CPU=" << cpu_hist[i]
                << " GPU=" << gpu_hist[i] << "\n";
    fail_and_exit("histogram bins mismatch (GPU vs CPU)");
  }

  // -------------------------
  // PASS
  // -------------------------
  std::cout
      << "\n✅ QA PASS: feature engineering pipeline matches CPU reference\n";
  std::cout << "Histogram (10 bins) total: " << total_binned << "\n";
  std::cout << "First 3 normalized: [" << gpu_norm[0] << ", " << gpu_norm[1]
            << ", " << gpu_norm[2] << "]\n";

  // Cleanup
  HIP_CHECK(hipFree(d_features));
  HIP_CHECK(hipFree(d_normalized));
  HIP_CHECK(hipFree(d_min));
  HIP_CHECK(hipFree(d_max));
  HIP_CHECK(hipFree(d_histogram));
  HIP_CHECK(hipFree(d_temp_min));
  HIP_CHECK(hipFree(d_temp_max));
  HIP_CHECK(hipFree(d_temp_hist));

  return 0;
}

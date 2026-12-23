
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

// rocprim_etl_pipeline_qa.cpp
//
// QA Scenario: ETL-style pipeline correctness using rocPRIM
//   Extract (host input)
//   -> Transform (scale by 2)
//   -> Filter (select values > 100)
//   -> Sort (radix sort keys)
//   -> Dedupe (unique on sorted)
//   -> Validate against CPU reference (exact match)

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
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

static void safe_free(void *p) {
  if (p)
    HIP_CHECK(hipFree(p));
}

static void fail_and_exit(const char *msg) {
  std::cerr << "❌ QA FAIL: " << msg << std::endl;
  std::exit(1);
}

int main() {
  std::cout << "\n=== rocPRIM QA Scenario: ETL Pipeline (CPU reference "
               "validated) ===\n\n";

  // -------------------------
  // Input (Extract)
  // -------------------------
  const size_t size = 100000;
  std::vector<int> input(size);

  // Deterministic pattern with duplicates:
  // ((i % 1000) * 0.5) truncates to int => 0..499 repeated.
  for (size_t i = 0; i < size; i++)
    input[i] = static_cast<int>((i % 1000) * 0.5);

  std::cout << "Input: " << size << " records\n";
  std::cout << "Sample input: [" << input[0] << ", " << input[1] << ", "
            << input[2] << ", ...]\n";

  // -------------------------
  // CPU reference pipeline (ground truth)
  // -------------------------
  std::vector<int> cpu_scaled(size);
  std::transform(input.begin(), input.end(), cpu_scaled.begin(),
                 [](int x) { return x * 2; });

  std::vector<int> cpu_filtered;
  cpu_filtered.reserve(size);
  for (int x : cpu_scaled) {
    if (x > 100)
      cpu_filtered.push_back(x);
  }
  const size_t cpu_num_filtered = cpu_filtered.size();

  std::sort(cpu_filtered.begin(), cpu_filtered.end());
  cpu_filtered.erase(std::unique(cpu_filtered.begin(), cpu_filtered.end()),
                     cpu_filtered.end());
  const size_t cpu_num_unique = cpu_filtered.size();

  std::cout << "\nCPU reference:\n";
  std::cout << "  Filtered count: " << cpu_num_filtered << "\n";
  std::cout << "  Unique count:   " << cpu_num_unique << "\n";

  if (cpu_num_filtered == 0) {
    std::cout
        << "Nothing passes the filter on CPU; this scenario is trivial.\n";
    return 0;
  }

  // -------------------------
  // GPU allocations
  // -------------------------
  int *d_input = nullptr, *d_scaled = nullptr, *d_filtered = nullptr;
  int *d_sorted = nullptr, *d_unique = nullptr;

  HIP_CHECK(hipMalloc(&d_input, size * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_scaled, size * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_filtered, size * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_sorted, size * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_unique, size * sizeof(int)));

  HIP_CHECK(hipMemcpy(d_input, input.data(), size * sizeof(int),
                      hipMemcpyHostToDevice));

  // -------------------------
  // Stage 1: Transform (scale by 2)
  // -------------------------
  std::cout << "\nStage 1 (GPU): transform x -> 2x\n";
  HIP_CHECK(rocprim::transform(
      d_input, d_scaled, size, [] __device__(int x) { return x * 2; },
      hipStreamDefault));
  HIP_CHECK(hipStreamSynchronize(hipStreamDefault));

  // -------------------------
  // Stage 2: Filter (select values > 100)
  // -------------------------
  std::cout << "Stage 2 (GPU): select x > 100\n";

  size_t *d_num_selected = nullptr;
  HIP_CHECK(hipMalloc(&d_num_selected, sizeof(size_t)));

  void *d_temp_select = nullptr;
  size_t temp_select_bytes = 0;

  auto pred = [] __device__(int x) { return x > 100; };

  HIP_CHECK(rocprim::select(nullptr, temp_select_bytes, d_scaled, d_filtered,
                            d_num_selected, size, pred, hipStreamDefault));
  HIP_CHECK(hipMalloc(&d_temp_select, temp_select_bytes));

  HIP_CHECK(rocprim::select(d_temp_select, temp_select_bytes, d_scaled,
                            d_filtered, d_num_selected, size, pred,
                            hipStreamDefault));
  HIP_CHECK(hipStreamSynchronize(hipStreamDefault));

  size_t gpu_num_filtered = 0;
  HIP_CHECK(hipMemcpy(&gpu_num_filtered, d_num_selected, sizeof(size_t),
                      hipMemcpyDeviceToHost));

  std::cout << "  GPU filtered count: " << gpu_num_filtered << "\n";
  if (gpu_num_filtered != cpu_num_filtered) {
    fail_and_exit("Filtered count mismatch (GPU vs CPU)");
  }

  if (gpu_num_filtered == 0) {
    // This shouldn't happen if CPU had >0, but keep it safe.
    fail_and_exit("GPU filtered count is 0 while CPU is non-zero");
  }

  // -------------------------
  // Stage 3: Sort filtered data
  // -------------------------
  std::cout << "Stage 3 (GPU): radix_sort_keys\n";
  void *d_temp_sort = nullptr;
  size_t temp_sort_bytes = 0;

  HIP_CHECK(rocprim::radix_sort_keys(nullptr, temp_sort_bytes, d_filtered,
                                     d_sorted, gpu_num_filtered, 0,
                                     sizeof(int) * 8, hipStreamDefault));
  HIP_CHECK(hipMalloc(&d_temp_sort, temp_sort_bytes));

  HIP_CHECK(rocprim::radix_sort_keys(d_temp_sort, temp_sort_bytes, d_filtered,
                                     d_sorted, gpu_num_filtered, 0,
                                     sizeof(int) * 8, hipStreamDefault));
  HIP_CHECK(hipStreamSynchronize(hipStreamDefault));

  // -------------------------
  // Stage 4: Unique (dedupe on sorted)
  // -------------------------
  std::cout << "Stage 4 (GPU): unique on sorted\n";

  size_t *d_num_unique = nullptr;
  HIP_CHECK(hipMalloc(&d_num_unique, sizeof(size_t)));

  void *d_temp_unique = nullptr;
  size_t temp_unique_bytes = 0;

  HIP_CHECK(rocprim::unique(nullptr, temp_unique_bytes, d_sorted, d_unique,
                            d_num_unique, gpu_num_filtered,
                            rocprim::equal_to<int>{}, hipStreamDefault));
  HIP_CHECK(hipMalloc(&d_temp_unique, temp_unique_bytes));

  HIP_CHECK(rocprim::unique(d_temp_unique, temp_unique_bytes, d_sorted,
                            d_unique, d_num_unique, gpu_num_filtered,
                            rocprim::equal_to<int>{}, hipStreamDefault));
  HIP_CHECK(hipStreamSynchronize(hipStreamDefault));

  size_t gpu_num_unique = 0;
  HIP_CHECK(hipMemcpy(&gpu_num_unique, d_num_unique, sizeof(size_t),
                      hipMemcpyDeviceToHost));

  std::cout << "  GPU unique count: " << gpu_num_unique << "\n";
  if (gpu_num_unique != cpu_num_unique) {
    fail_and_exit("Unique count mismatch (GPU vs CPU)");
  }

  // -------------------------
  // Copy GPU output back and validate exact equality vs CPU reference
  // -------------------------
  std::vector<int> gpu_output(gpu_num_unique);
  HIP_CHECK(hipMemcpy(gpu_output.data(), d_unique, gpu_num_unique * sizeof(int),
                      hipMemcpyDeviceToHost));

  // Invariants (extra checks)
  if (!std::is_sorted(gpu_output.begin(), gpu_output.end()))
    fail_and_exit("GPU output is not sorted");

  if (std::adjacent_find(gpu_output.begin(), gpu_output.end()) !=
      gpu_output.end())
    fail_and_exit("GPU output contains adjacent duplicates (unique failed)");

  // Strongest check: exact output match
  if (gpu_output != cpu_filtered) {
    // Print a small diff hint
    size_t mismatch = 0;
    size_t min_n = std::min(gpu_output.size(), cpu_filtered.size());
    for (size_t i = 0; i < min_n; ++i) {
      if (gpu_output[i] != cpu_filtered[i]) {
        mismatch = i;
        break;
      }
    }
    std::cerr << "First mismatch at index " << mismatch
              << " | GPU=" << gpu_output[mismatch]
              << " CPU=" << cpu_filtered[mismatch] << "\n";
    fail_and_exit("GPU output does not match CPU reference");
  }

  std::cout << "\nQA PASS: GPU pipeline matches CPU reference exactly\n";
  std::cout << "  Final unique records: " << gpu_num_unique << "\n";

  if (gpu_num_unique >= 5) {
    std::cout << "Sample output: [" << gpu_output[0] << ", " << gpu_output[1]
              << ", " << gpu_output[2] << ", " << gpu_output[3] << ", "
              << gpu_output[4] << ", ..., " << gpu_output.back() << "]\n";
  } else {
    std::cout << "Output: ";
    for (auto v : gpu_output)
      std::cout << v << " ";
    std::cout << "\n";
  }

  // -------------------------
  // Cleanup
  // -------------------------
  HIP_CHECK(hipFree(d_input));
  HIP_CHECK(hipFree(d_scaled));
  HIP_CHECK(hipFree(d_filtered));
  HIP_CHECK(hipFree(d_sorted));
  HIP_CHECK(hipFree(d_unique));

  HIP_CHECK(hipFree(d_num_selected));
  HIP_CHECK(hipFree(d_num_unique));

  safe_free(d_temp_select);
  safe_free(d_temp_sort);
  safe_free(d_temp_unique);

  return 0;
}

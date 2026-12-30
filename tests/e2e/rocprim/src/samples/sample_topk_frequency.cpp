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

// rocprim_topk_frequency_qa.cpp
//
// QA Scenario: Top-K frequency analysis using rocPRIM
// Pipeline:
//   1) radix_sort_keys (group identical keys)
//   2) run_length_encode (unique keys + counts)
//   3) radix_sort_pairs_desc (sort by counts descending; tie-break by key)
//   4) take top-K
//
// QA validations (pass/fail):
//   - GPU RLE unique+counts match CPU frequency map exactly
//   - GPU top-K (key,count) matches CPU top-K exactly
//   - Sum of all GPU counts == N
//   - Top-K counts are non-increasing
//
// Note on ties:
//   If counts tie, we break ties by smaller key first in the CPU reference.
//   GPU sort is validated against that same rule by applying a secondary CPU
//   sort key.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <unordered_map>
#include <utility>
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
  std::cerr << "QA FAIL: " << msg << std::endl;
  std::exit(1);
}

int main() {
  std::cout << "\n=== rocPRIM QA Scenario: Top-K Frequency (CPU reference "
               "validated) ===\n\n";

  // -------------------------
  // Input dataset (deterministic)
  // -------------------------
  const size_t size = 100000;
  std::vector<int> input(size);

  // Controlled frequency distribution:
  // 42 -> 30000
  // 17 -> 20000
  // 99 -> 15000
  // 5  -> 10000
  // 73 -> 7000
  // Others: rare items in [200..299]
  for (size_t i = 0; i < size; i++) {
    if (i < 30000)
      input[i] = 42;
    else if (i < 50000)
      input[i] = 17;
    else if (i < 65000)
      input[i] = 99;
    else if (i < 75000)
      input[i] = 5;
    else if (i < 82000)
      input[i] = 73;
    else
      input[i] = static_cast<int>((i % 100) + 200);
  }

  // Deterministic shuffle (reproducible)
  std::mt19937 rng(12345);
  std::shuffle(input.begin(), input.end(), rng);

  std::cout << "Input: " << size << " elements (mixed frequencies)\n";

  // -------------------------
  // CPU reference (ground truth counts + top-k)
  // -------------------------
  std::unordered_map<int, int> cpu_counts;
  cpu_counts.reserve(1024);
  for (int x : input)
    cpu_counts[x]++;

  std::vector<std::pair<int, int>> cpu_items;
  cpu_items.reserve(cpu_counts.size());
  for (const auto &kv : cpu_counts)
    cpu_items.emplace_back(kv.first, kv.second);

  // Sort by count desc, tie-break by key asc (deterministic)
  std::sort(cpu_items.begin(), cpu_items.end(),
            [](const auto &a, const auto &b) {
              if (a.second != b.second)
                return a.second > b.second;
              return a.first < b.first;
            });

  const int top_k = std::min<int>(10, static_cast<int>(cpu_items.size()));
  std::vector<int> cpu_top_keys(top_k);
  std::vector<int> cpu_top_counts(top_k);
  for (int i = 0; i < top_k; i++) {
    cpu_top_keys[i] = cpu_items[i].first;
    cpu_top_counts[i] = cpu_items[i].second;
  }

  // -------------------------
  // GPU allocations
  // -------------------------
  int *d_input = nullptr, *d_sorted = nullptr;
  HIP_CHECK(hipMalloc(&d_input, size * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_sorted, size * sizeof(int)));
  HIP_CHECK(hipMemcpy(d_input, input.data(), size * sizeof(int),
                      hipMemcpyHostToDevice));

  // -------------------------
  // Step 1: Sort keys (group identical keys)
  // -------------------------
  void *d_temp_sort = nullptr;
  size_t temp_sort_bytes = 0;
  HIP_CHECK(rocprim::radix_sort_keys(nullptr, temp_sort_bytes, d_input,
                                     d_sorted, size, 0, sizeof(int) * 8,
                                     hipStreamDefault));
  HIP_CHECK(hipMalloc(&d_temp_sort, temp_sort_bytes));
  HIP_CHECK(rocprim::radix_sort_keys(d_temp_sort, temp_sort_bytes, d_input,
                                     d_sorted, size, 0, sizeof(int) * 8,
                                     hipStreamDefault));
  HIP_CHECK(hipStreamSynchronize(hipStreamDefault));

  // -------------------------
  // Step 2: Run-length encode (unique keys + counts)
  // -------------------------
  int *d_unique_out = nullptr;
  int *d_counts_out = nullptr;
  size_t *d_runs_count = nullptr;

  HIP_CHECK(hipMalloc(&d_unique_out, size * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_counts_out, size * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_runs_count, sizeof(size_t)));

  void *d_temp_rle = nullptr;
  size_t temp_rle_bytes = 0;

  HIP_CHECK(rocprim::run_length_encode(nullptr, temp_rle_bytes, d_sorted, size,
                                       d_unique_out, d_counts_out, d_runs_count,
                                       hipStreamDefault));
  HIP_CHECK(hipMalloc(&d_temp_rle, temp_rle_bytes));

  HIP_CHECK(rocprim::run_length_encode(d_temp_rle, temp_rle_bytes, d_sorted,
                                       size, d_unique_out, d_counts_out,
                                       d_runs_count, hipStreamDefault));
  HIP_CHECK(hipStreamSynchronize(hipStreamDefault));

  size_t num_unique = 0;
  HIP_CHECK(hipMemcpy(&num_unique, d_runs_count, sizeof(size_t),
                      hipMemcpyDeviceToHost));
  if (num_unique == 0)
    fail_and_exit("GPU run_length_encode returned 0 unique keys");

  // Copy GPU RLE outputs back for full validation
  std::vector<int> gpu_unique(num_unique);
  std::vector<int> gpu_counts(num_unique);
  HIP_CHECK(hipMemcpy(gpu_unique.data(), d_unique_out, num_unique * sizeof(int),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(gpu_counts.data(), d_counts_out, num_unique * sizeof(int),
                      hipMemcpyDeviceToHost));

  // Invariant: total counts must equal N
  int64_t sum_counts = 0;
  for (int c : gpu_counts)
    sum_counts += c;
  if (sum_counts != static_cast<int64_t>(size))
    fail_and_exit("Sum of GPU RLE counts != N");

  // Validate GPU counts match CPU counts for ALL keys
  {
    std::unordered_map<int, int> gpu_map;
    gpu_map.reserve(num_unique * 2);
    for (size_t i = 0; i < num_unique; i++)
      gpu_map[gpu_unique[i]] = gpu_counts[i];

    if (gpu_map.size() != cpu_counts.size())
      fail_and_exit("Unique key count mismatch (GPU vs CPU)");

    for (const auto &kv : cpu_counts) {
      auto it = gpu_map.find(kv.first);
      if (it == gpu_map.end())
        fail_and_exit("GPU missing a key present in CPU counts");
      if (it->second != kv.second)
        fail_and_exit("Count mismatch for a key (GPU vs CPU)");
    }
  }

  // -------------------------
  // Step 3: Sort by frequency (counts desc)
  // -------------------------
  int *d_unique_sorted = nullptr;
  int *d_counts_sorted = nullptr;
  HIP_CHECK(hipMalloc(&d_unique_sorted, num_unique * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_counts_sorted, num_unique * sizeof(int)));

  void *d_temp_sort_pairs = nullptr;
  size_t temp_sort_pairs_bytes = 0;

  // Sort pairs by counts descending, carrying keys along.
  HIP_CHECK(rocprim::radix_sort_pairs_desc(
      nullptr, temp_sort_pairs_bytes, d_counts_out, d_counts_sorted,
      d_unique_out, d_unique_sorted, num_unique, 0, sizeof(int) * 8,
      hipStreamDefault));
  HIP_CHECK(hipMalloc(&d_temp_sort_pairs, temp_sort_pairs_bytes));

  HIP_CHECK(rocprim::radix_sort_pairs_desc(
      d_temp_sort_pairs, temp_sort_pairs_bytes, d_counts_out, d_counts_sorted,
      d_unique_out, d_unique_sorted, num_unique, 0, sizeof(int) * 8,
      hipStreamDefault));
  HIP_CHECK(hipStreamSynchronize(hipStreamDefault));

  // Copy top-K back
  std::vector<int> top_keys(top_k);
  std::vector<int> top_counts(top_k);

  HIP_CHECK(hipMemcpy(top_keys.data(), d_unique_sorted, top_k * sizeof(int),
                      hipMemcpyDeviceToHost));
  HIP_CHECK(hipMemcpy(top_counts.data(), d_counts_sorted, top_k * sizeof(int),
                      hipMemcpyDeviceToHost));

  // Invariant: counts must be non-increasing in the top-k list
  for (int i = 1; i < top_k; i++) {
    if (top_counts[i] > top_counts[i - 1])
      fail_and_exit("Top-K counts not non-increasing");
  }

  // Strong validation: compare to CPU reference top-k
  // NOTE: GPU may choose a different order for exact ties depending on
  // stability/tie-breaking. We enforce a deterministic rule by also sorting the
  // GPU top-k with the same comparator before comparing.
  std::vector<std::pair<int, int>> gpu_top(top_k);
  std::vector<std::pair<int, int>> cpu_top(top_k);
  for (int i = 0; i < top_k; i++) {
    gpu_top[i] = {top_keys[i], top_counts[i]};
    cpu_top[i] = {cpu_top_keys[i], cpu_top_counts[i]};
  }

  auto top_cmp = [](const auto &a, const auto &b) {
    if (a.second != b.second)
      return a.second > b.second;
    return a.first < b.first;
  };
  std::sort(gpu_top.begin(), gpu_top.end(), top_cmp);
  std::sort(cpu_top.begin(), cpu_top.end(), top_cmp);

  if (gpu_top != cpu_top) {
    std::cerr << "CPU Top-K vs GPU Top-K mismatch\n";
    std::cerr << "CPU:\n";
    for (int i = 0; i < top_k; i++)
      std::cerr << "  " << cpu_top[i].first << " -> " << cpu_top[i].second
                << "\n";
    std::cerr << "GPU:\n";
    for (int i = 0; i < top_k; i++)
      std::cerr << "  " << gpu_top[i].first << " -> " << gpu_top[i].second
                << "\n";
    fail_and_exit("Top-K mismatch (GPU vs CPU)");
  }

  // Display results
  std::cout << "\nQA PASS: GPU frequency analysis matches CPU reference\n";
  std::cout << "Top-" << top_k << " (key -> count):\n";
  for (int i = 0; i < top_k; i++) {
    std::cout << "  " << (i + 1) << ". " << cpu_top[i].first << " -> "
              << cpu_top[i].second << "\n";
  }

  // Cleanup
  HIP_CHECK(hipFree(d_input));
  HIP_CHECK(hipFree(d_sorted));
  HIP_CHECK(hipFree(d_unique_out));
  HIP_CHECK(hipFree(d_counts_out));
  HIP_CHECK(hipFree(d_runs_count));
  HIP_CHECK(hipFree(d_unique_sorted));
  HIP_CHECK(hipFree(d_counts_sorted));

  safe_free(d_temp_sort);
  safe_free(d_temp_rle);
  safe_free(d_temp_sort_pairs);

  return 0;
}

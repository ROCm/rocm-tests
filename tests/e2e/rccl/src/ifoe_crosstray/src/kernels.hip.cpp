// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "kernels.hpp"

#include "checks.hpp"

#include <algorithm>
#include <cstdint>

namespace ifoe {
namespace {

/** Initialize a potentially multi-GiB buffer using a grid-stride loop. */
__global__ void fillKernel(float* buffer, std::size_t count, float value) {
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t index = start; index < count; index += stride) {
    buffer[index] = value;
  }
}

/** Count values that do not exactly match a deterministic expected value. */
__global__ void validateValueKernel(const float* buffer, std::size_t count,
                                    float expected,
                                    unsigned long long* mismatch_count) {
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * gridDim.x;
  unsigned long long local = 0;
  for (std::size_t index = start; index < count; index += stride) {
    local += buffer[index] != expected;
  }
  if (local != 0) {
    atomicAdd(mismatch_count, local);
  }
}

/** Validate that each AllGather segment contains its source-rank value. */
__global__ void validateGatherKernel(const float* buffer,
                                     std::size_t elements_per_rank,
                                     std::size_t total_count,
                                     unsigned long long* mismatch_count) {
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride =
      static_cast<std::size_t>(blockDim.x) * gridDim.x;
  unsigned long long local = 0;
  for (std::size_t index = start; index < total_count; index += stride) {
    const float expected =
        static_cast<float>(index / elements_per_rank + 1U);
    local += buffer[index] != expected;
  }
  if (local != 0) {
    atomicAdd(mismatch_count, local);
  }
}

/** Choose a bounded launch grid and rely on grid-stride kernels for coverage. */
dim3 launchGrid(std::size_t count) {
  constexpr unsigned int kThreads = 256;
  constexpr std::size_t kMaximumBlocks = 65535;
  const auto blocks =
      std::max<std::size_t>(1, std::min(kMaximumBlocks,
                                        (count + kThreads - 1) / kThreads));
  return dim3(static_cast<unsigned int>(blocks));
}

}  // namespace

void launchFill(float* buffer, std::size_t count, float value,
                hipStream_t stream) {
  constexpr unsigned int kThreads = 256;
  hipLaunchKernelGGL(fillKernel, launchGrid(count), dim3(kThreads), 0, stream,
                     buffer, count, value);
  HIP_CHECK(hipGetLastError());
}

void launchValidateAllReduce(const float* buffer, std::size_t count,
                             float expected,
                             unsigned long long* mismatch_count,
                             hipStream_t stream) {
  constexpr unsigned int kThreads = 256;
  hipLaunchKernelGGL(validateValueKernel, launchGrid(count), dim3(kThreads), 0,
                     stream, buffer, count, expected, mismatch_count);
  HIP_CHECK(hipGetLastError());
}

void launchValidateAllGather(const float* buffer,
                             std::size_t elements_per_rank, int rank_count,
                             unsigned long long* mismatch_count,
                             hipStream_t stream) {
  const std::size_t total_count =
      elements_per_rank * static_cast<std::size_t>(rank_count);
  constexpr unsigned int kThreads = 256;
  hipLaunchKernelGGL(validateGatherKernel, launchGrid(total_count),
                     dim3(kThreads), 0, stream, buffer, elements_per_rank,
                     total_count, mismatch_count);
  HIP_CHECK(hipGetLastError());
}

}  // namespace ifoe

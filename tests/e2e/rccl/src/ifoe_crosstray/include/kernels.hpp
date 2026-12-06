// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>

namespace ifoe {

/** Fill a floating-point device buffer with one deterministic value. */
void launchFill(float* buffer, std::size_t count, float value,
                hipStream_t stream);

/** Count values that differ from the expected AllReduce sum. */
void launchValidateAllReduce(const float* buffer, std::size_t count,
                             float expected,
                             unsigned long long* mismatch_count,
                             hipStream_t stream);

/** Count rank-segment mismatches in an AllGather receive buffer. */
void launchValidateAllGather(const float* buffer, std::size_t elements_per_rank,
                             int rank_count,
                             unsigned long long* mismatch_count,
                             hipStream_t stream);

}  // namespace ifoe

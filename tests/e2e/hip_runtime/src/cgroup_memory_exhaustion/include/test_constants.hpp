// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>

constexpr uint64_t kCgroupLimitBytes = 32ull << 30;
constexpr uint64_t kMinRequestBytes = 200ull << 20;
constexpr uint64_t kMaxRequestBytes = 5ull << 30;
constexpr double kMaxSubmitSeconds = 10.0;

// Room for driver allocations while requests are still being submitted.
constexpr uint64_t kWorkerHeadroomBytes = 256ull << 20;

// Stay this far under memory.limit_in_bytes. The next fault is the OOM killer,
// which ends the worker before the submission status can be read.
constexpr uint64_t kCapMarginBytes = 8ull << 20;

constexpr size_t kInferenceBytes = 4ull << 20;
constexpr int kWorkerCount = 4;
constexpr unsigned int kBlockSize = 256;
constexpr unsigned int kGridSize = 128;
constexpr float kEpilogueScale = 1.0001f;
constexpr float kEpilogueBias = 0.01f;

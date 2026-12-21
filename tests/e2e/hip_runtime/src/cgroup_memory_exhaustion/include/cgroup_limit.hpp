// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

/// Hierarchy that exposes the memory controller for this process.
enum class CgroupVersion { kV1, kV2 };

/// CPU-memory cgroup that contains the calling process (cgroup v1 or v2).
class CgroupLimit {
 public:
  /// Opens this process's memory cgroup.
  ///
  /// @param out Receives the cgroup when the call succeeds.
  /// @param error Receives the reason when the call fails.
  /// @return true when the limit file was read.
  static bool Open(CgroupLimit* out, std::string* error);

  /// Hard cap from memory.limit_in_bytes (v1) or memory.max (v2).
  uint64_t limitBytes() const { return limitBytes_; }

  /// Absolute cgroup directory.
  const std::string& path() const { return path_; }

  /// Hierarchy this cgroup was opened from.
  CgroupVersion version() const { return version_; }

  /// Name of the file the limit was read from.
  const char* limitFileName() const;

  /// Reads memory.usage_in_bytes (v1) or memory.current (v2).
  bool usageBytes(uint64_t* value, std::string* error) const;

  /// Reads memory.failcnt (v1) or the "max" row of memory.events (v2).
  bool failCount(uint64_t* value, std::string* error) const;

  CgroupLimit() = default;

 private:
  std::string path_;
  uint64_t limitBytes_ = 0;
  CgroupVersion version_ = CgroupVersion::kV2;
};

/// Writes every byte so the cgroup charges the pages.
void MakeResident(void* data, size_t bytes);

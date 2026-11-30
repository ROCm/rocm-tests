// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

/// CPU-memory cgroup that contains the calling process (cgroup v1).
class CgroupLimit {
 public:
  /// Opens this process's memory cgroup.
  ///
  /// @param out Receives the cgroup when the call succeeds.
  /// @param error Receives the reason when the call fails.
  /// @return true when the limit file was read.
  static bool Open(CgroupLimit* out, std::string* error);

  /// Hard cap from memory.limit_in_bytes.
  uint64_t limitBytes() const { return limitBytes_; }

  /// Absolute cgroup directory, under /sys/fs/cgroup/memory.
  const std::string& path() const { return path_; }

  /// Reads memory.usage_in_bytes.
  bool usageBytes(uint64_t* value, std::string* error) const;

  /// Reads memory.failcnt.
  bool failCount(uint64_t* value, std::string* error) const;

  CgroupLimit() = default;

 private:
  bool readCounter(const char* name, uint64_t* value, std::string* error) const;

  std::string path_;
  uint64_t limitBytes_ = 0;
};

/// Writes every byte so the cgroup charges the pages.
void MakeResident(void* data, size_t bytes);

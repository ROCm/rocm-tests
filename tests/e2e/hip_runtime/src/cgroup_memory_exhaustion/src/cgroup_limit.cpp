// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "cgroup_limit.hpp"

#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

namespace {

constexpr char kV1MemoryRoot[] = "/sys/fs/cgroup/memory";
constexpr char kV2Root[] = "/sys/fs/cgroup";

bool parseUint64(const std::string& token, uint64_t* value) {
  unsigned long long parsed = 0;
  std::istringstream parser(token);
  if (!(parser >> parsed)) {
    return false;
  }
  *value = static_cast<uint64_t>(parsed);
  return true;
}

bool readUint64File(const std::string& path, uint64_t* value, std::string* error) {
  std::ifstream input(path);
  if (!input) {
    *error = "cannot open " + path;
    return false;
  }
  std::string token;
  input >> token;
  if (!input) {
    *error = "cannot parse " + path;
    return false;
  }
  // cgroup v2 spells an absent limit as "max" instead of a large number.
  if (token == "max") {
    *value = std::numeric_limits<uint64_t>::max();
    return true;
  }
  if (!parseUint64(token, value)) {
    *error = "cannot parse " + path;
    return false;
  }
  return true;
}

/// Splits a /proc/self/cgroup line into its controller list and relative path.
bool splitCgroupLine(const std::string& line, std::string* controllers, std::string* relative) {
  const std::size_t first = line.find(':');
  if (first == std::string::npos) {
    return false;
  }
  const std::size_t second = line.find(':', first + 1);
  if (second == std::string::npos) {
    return false;
  }
  *controllers = line.substr(first + 1, second - first - 1);
  *relative = line.substr(second + 1);
  return true;
}

}  // namespace

bool CgroupLimit::Open(CgroupLimit* out, std::string* error) {
  std::ifstream proc("/proc/self/cgroup");
  if (!proc) {
    *error = "cannot read /proc/self/cgroup";
    return false;
  }

  std::string v1Relative;
  std::string v2Relative;
  std::string line;
  while (std::getline(proc, line)) {
    std::string controllers;
    std::string relative;
    if (!splitCgroupLine(line, &controllers, &relative)) {
      continue;
    }
    if (controllers == "memory") {
      v1Relative = relative;
    } else if (controllers.empty()) {
      // The unified hierarchy has no controller name in its entry.
      v2Relative = relative;
    }
  }

  CgroupLimit cgroup;
  if (!v1Relative.empty()) {
    cgroup.version_ = CgroupVersion::kV1;
    cgroup.path_ = kV1MemoryRoot + v1Relative;
  } else if (!v2Relative.empty()) {
    cgroup.version_ = CgroupVersion::kV2;
    cgroup.path_ = v2Relative == "/" ? kV2Root : kV2Root + v2Relative;
  } else {
    *error = "process has no memory cgroup";
    return false;
  }

  const std::string limitPath = cgroup.path_ + "/" + cgroup.limitFileName();
  if (!readUint64File(limitPath, &cgroup.limitBytes_, error)) {
    return false;
  }
  *out = cgroup;
  return true;
}

const char* CgroupLimit::limitFileName() const {
  return version_ == CgroupVersion::kV1 ? "memory.limit_in_bytes" : "memory.max";
}

bool CgroupLimit::usageBytes(uint64_t* value, std::string* error) const {
  const char* name =
      version_ == CgroupVersion::kV1 ? "memory.usage_in_bytes" : "memory.current";
  return readUint64File(path_ + "/" + name, value, error);
}

bool CgroupLimit::failCount(uint64_t* value, std::string* error) const {
  if (version_ == CgroupVersion::kV1) {
    return readUint64File(path_ + "/memory.failcnt", value, error);
  }

  // cgroup v2 drops failcnt; the "max" row of memory.events counts the same
  // allocation attempts that were refused at the limit.
  const std::string path = path_ + "/memory.events";
  std::ifstream input(path);
  if (!input) {
    *error = "cannot open " + path;
    return false;
  }
  std::string key;
  std::string token;
  while (input >> key >> token) {
    if (key == "max") {
      if (!parseUint64(token, value)) {
        *error = "cannot parse max row in " + path;
        return false;
      }
      return true;
    }
  }
  *error = "no max row in " + path;
  return false;
}

void MakeResident(void* data, size_t bytes) {
  if (data == nullptr || bytes == 0) {
    return;
  }
  std::memset(data, 0x5a, bytes);
}

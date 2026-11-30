// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "cgroup_limit.hpp"

#include <cstring>
#include <fstream>
#include <string>

namespace {

bool readUint64File(const std::string& path, uint64_t* value, std::string* error) {
  std::ifstream input(path);
  if (!input) {
    *error = "cannot open " + path;
    return false;
  }
  unsigned long long parsed = 0;
  input >> parsed;
  if (!input) {
    *error = "cannot parse " + path;
    return false;
  }
  *value = static_cast<uint64_t>(parsed);
  return true;
}

}  // namespace

bool CgroupLimit::Open(CgroupLimit* out, std::string* error) {
  std::ifstream proc("/proc/self/cgroup");
  if (!proc) {
    *error = "cannot read /proc/self/cgroup";
    return false;
  }

  std::string relative;
  std::string line;
  while (std::getline(proc, line)) {
    const std::size_t first = line.find(':');
    const std::size_t second = line.find(':', first == std::string::npos ? 0 : first + 1);
    if (first == std::string::npos || second == std::string::npos) {
      continue;
    }
    const std::string controllers = line.substr(first + 1, second - first - 1);
    if (controllers == "memory") {
      relative = line.substr(second + 1);
      break;
    }
  }
  if (relative.empty()) {
    *error = "process has no cgroup v1 memory controller";
    return false;
  }

  CgroupLimit cgroup;
  cgroup.path_ = "/sys/fs/cgroup/memory" + relative;
  if (!readUint64File(cgroup.path_ + "/memory.limit_in_bytes", &cgroup.limitBytes_, error)) {
    return false;
  }
  *out = cgroup;
  return true;
}

bool CgroupLimit::readCounter(const char* name, uint64_t* value, std::string* error) const {
  return readUint64File(path_ + "/" + name, value, error);
}

bool CgroupLimit::usageBytes(uint64_t* value, std::string* error) const {
  return readCounter("memory.usage_in_bytes", value, error);
}

bool CgroupLimit::failCount(uint64_t* value, std::string* error) const {
  return readCounter("memory.failcnt", value, error);
}

void MakeResident(void* data, size_t bytes) {
  if (data == nullptr || bytes == 0) {
    return;
  }
  std::memset(data, 0x5a, bytes);
}

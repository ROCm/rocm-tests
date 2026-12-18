// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <string>

struct CheckResult {
  std::string name;
  bool passed = false;
  std::string detail;
};

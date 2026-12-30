// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>

// Host-side HIP status check. Throws so stack unwinding runs hipFree / hipStreamDestroy.
class HipStatusError : public std::runtime_error {
 public:
  HipStatusError(const std::string& what, hipError_t status)
      : std::runtime_error(what), code(status) {}

  hipError_t code;
};

#define HIP_CHECK(expr)                                                                 \
  do {                                                                                  \
    const hipError_t hip_check_status_ = (expr);                                        \
    if (hip_check_status_ != hipSuccess) {                                              \
      throw HipStatusError(std::string(#expr) + " failed: " +                           \
                               hipGetErrorString(hip_check_status_),                    \
                           hip_check_status_);                                          \
    }                                                                                   \
  } while (0)

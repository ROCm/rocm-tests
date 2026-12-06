// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <hip/hip_runtime.h>
#include <mpi.h>
#include <rccl/rccl.h>

#include <stdexcept>
#include <string>

namespace ifoe {

/** Build a detailed exception message containing source location. */
inline std::runtime_error makeError(const char* api, const char* detail,
                                    const char* file, int line) {
  return std::runtime_error(std::string(api) + " failed at " + file + ":" +
                            std::to_string(line) + ": " + detail);
}

/** Check one HIP return code and throw on failure. */
inline void checkHip(hipError_t status, const char* expression, const char* file,
                     int line) {
  if (status != hipSuccess) {
    throw makeError(expression, hipGetErrorString(status), file, line);
  }
}

/** Check one RCCL return code and throw on failure. */
inline void checkRccl(ncclResult_t status, const char* expression,
                      const char* file, int line) {
  if (status != ncclSuccess) {
    throw makeError(expression, ncclGetErrorString(status), file, line);
  }
}

/** Check one MPI return code and throw with the implementation's error text. */
inline void checkMpi(int status, const char* expression, const char* file,
                     int line) {
  if (status != MPI_SUCCESS) {
    char message[MPI_MAX_ERROR_STRING] = {};
    int length = 0;
    MPI_Error_string(status, message, &length);
    throw makeError(expression, std::string(message, length).c_str(), file,
                    line);
  }
}

}  // namespace ifoe

#define HIP_CHECK(expression) \
  ::ifoe::checkHip((expression), #expression, __FILE__, __LINE__)
#define RCCL_CHECK(expression) \
  ::ifoe::checkRccl((expression), #expression, __FILE__, __LINE__)
#define MPI_CHECK(expression) \
  ::ifoe::checkMpi((expression), #expression, __FILE__, __LINE__)

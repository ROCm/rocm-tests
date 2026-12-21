// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <hip/hip_runtime_api.h>

#include <string>
#include <vector>

/// One HIP stream used as an inference submission path.
class InferenceSession {
 public:
  /// @param deviceIndex HIP device ordinal.
  explicit InferenceSession(int deviceIndex);
  ~InferenceSession();

  InferenceSession(const InferenceSession&) = delete;
  InferenceSession& operator=(const InferenceSession&) = delete;

  /// Creates the stream and the device buffers used by Submit().
  ///
  /// @param error Receives the HIP error string when initialization fails.
  /// @return true when a warmup is not yet required and the stream is ready.
  bool initialize(std::string* error);

  /// Submits one inference step on this stream.
  ///
  /// Copies kInferenceBytes from @p hostInput to the device, launches the
  /// scale-bias-relu epilogue with hipLaunchKernelEx, copies the result back,
  /// and synchronizes the stream.
  ///
  /// @param hostInput At least kInferenceBytes of resident host memory.
  /// @return The first HIP status that is not hipSuccess, or hipSuccess.
  hipError_t submit(const void* hostInput);

  const hipDeviceProp_t& deviceProperties() const { return properties_; }

 private:
  int deviceIndex_;
  hipDeviceProp_t properties_{};
  hipStream_t stream_ = nullptr;
  void* deviceInput_ = nullptr;
  void* deviceOutput_ = nullptr;
  std::vector<unsigned char> hostOutput_;
  bool ready_ = false;
};

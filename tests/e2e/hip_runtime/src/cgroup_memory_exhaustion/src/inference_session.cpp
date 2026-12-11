// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "inference_session.hpp"

#include "test_constants.hpp"

#include <hip/hip_runtime.h>

namespace {

__global__ void applyInferenceEpilogue(const float* input, float* output, size_t count, float scale,
                                       float bias) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += stride) {
    const float value = input[i] * scale + bias;
    output[i] = value > 0.f ? value : 0.f;
  }
}

}  // namespace

InferenceSession::InferenceSession(int deviceIndex) : deviceIndex_(deviceIndex) {}

InferenceSession::~InferenceSession() {
  if (stream_ == nullptr) {
    return;
  }
  if (deviceInput_ != nullptr) {
    (void)hipFreeAsync(deviceInput_, stream_);
    deviceInput_ = nullptr;
  }
  if (deviceOutput_ != nullptr) {
    (void)hipFreeAsync(deviceOutput_, stream_);
    deviceOutput_ = nullptr;
  }
  (void)hipStreamSynchronize(stream_);
  (void)hipStreamDestroy(stream_);
  stream_ = nullptr;
}

bool InferenceSession::initialize(std::string* error) {
  hipError_t err = hipSetDevice(deviceIndex_);
  if (err != hipSuccess) {
    *error = hipGetErrorString(err);
    return false;
  }
  err = hipGetDeviceProperties(&properties_, deviceIndex_);
  if (err != hipSuccess) {
    *error = hipGetErrorString(err);
    return false;
  }
  err = hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking);
  if (err != hipSuccess) {
    *error = hipGetErrorString(err);
    return false;
  }
  err = hipMallocAsync(&deviceInput_, kInferenceBytes, stream_);
  if (err != hipSuccess) {
    *error = hipGetErrorString(err);
    return false;
  }
  err = hipMallocAsync(&deviceOutput_, kInferenceBytes, stream_);
  if (err != hipSuccess) {
    *error = hipGetErrorString(err);
    return false;
  }
  err = hipMemsetAsync(deviceInput_, 0, kInferenceBytes, stream_);
  if (err != hipSuccess) {
    *error = hipGetErrorString(err);
    return false;
  }
  err = hipMemsetAsync(deviceOutput_, 0, kInferenceBytes, stream_);
  if (err != hipSuccess) {
    *error = hipGetErrorString(err);
    return false;
  }
  err = hipStreamSynchronize(stream_);
  if (err != hipSuccess) {
    *error = hipGetErrorString(err);
    return false;
  }
  hostOutput_.resize(kInferenceBytes);
  ready_ = true;
  return true;
}

hipError_t InferenceSession::submit(const void* hostInput) {
  if (!ready_ || hostInput == nullptr) {
    return hipErrorInvalidValue;
  }
  hipError_t err = hipSetDevice(deviceIndex_);
  if (err != hipSuccess) {
    return err;
  }

  err = hipMemcpyAsync(deviceInput_, hostInput, kInferenceBytes, hipMemcpyHostToDevice, stream_);
  if (err != hipSuccess) {
    return err;
  }

  const size_t count = kInferenceBytes / sizeof(float);
  hipLaunchConfig_t config{};
  config.gridDim = dim3(kGridSize);
  config.blockDim = dim3(kBlockSize);
  config.dynamicSmemBytes = 0;
  config.stream = stream_;
  config.attrs = nullptr;
  config.numAttrs = 0;
  err = hipLaunchKernelEx(&config, applyInferenceEpilogue, static_cast<const float*>(deviceInput_),
                          static_cast<float*>(deviceOutput_), count, kEpilogueScale, kEpilogueBias);
  if (err != hipSuccess) {
    return err;
  }
  err = hipGetLastError();
  if (err != hipSuccess) {
    return err;
  }

  err = hipMemcpyAsync(hostOutput_.data(), deviceOutput_, kInferenceBytes, hipMemcpyDeviceToHost,
                       stream_);
  if (err != hipSuccess) {
    return err;
  }
  return hipStreamSynchronize(stream_);
}

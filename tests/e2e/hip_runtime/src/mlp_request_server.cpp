#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kInputDim = 32;
constexpr int kHiddenDim = 64;
constexpr int kOutputDim = 16;
constexpr int kTrainBatch = 64;
constexpr int kNumWorkers = 4;
constexpr int kRequestsPerWorker = 256;
constexpr int kNumRequests = kNumWorkers * kRequestsPerWorker;
constexpr int kBlockSize = 256;
constexpr int kEagerTrainSteps = 3;
constexpr float kLearningRate = 0.05f;
constexpr float kRequestScale = 0.8f;
constexpr float kRequestBias = 0.05f;
constexpr float kTolerance = 1e-4f;
// Per-element updates are far smaller than kTolerance, which would hide a skipped update.
constexpr float kParamTolerance = 1e-7f;
constexpr size_t kMessageBufferSize = 512;

constexpr size_t kRequestBytes = static_cast<size_t>(kNumRequests) * kInputDim * sizeof(float);
constexpr size_t kServeHiddenBytes = static_cast<size_t>(kNumRequests) * kHiddenDim * sizeof(float);
constexpr size_t kServePredBytes = static_cast<size_t>(kNumRequests) * kOutputDim * sizeof(float);
constexpr size_t kScoreBytes = static_cast<size_t>(kNumRequests) * sizeof(float);

enum class ServerOutcome {
  kPass = 0,
  kFail = 1,
  kBlocked = 2,
};

enum class StageVerdict {
  kPass,
  kRuntimeAnomaly,
  kBlocked,
  kUnexpected,
};

enum class WorkerLifetime {
  kShortLived,
  kPersistent,
};

struct StreamHandle {
  hipStream_t handle = nullptr;

  StreamHandle() = default;
  ~StreamHandle() { reset(); }

  StreamHandle(const StreamHandle&) = delete;
  StreamHandle& operator=(const StreamHandle&) = delete;

  StreamHandle(StreamHandle&& other) noexcept
      : handle(std::exchange(other.handle, nullptr)) {}

  StreamHandle& operator=(StreamHandle&& other) noexcept {
    if (this != &other) {
      reset();
      handle = std::exchange(other.handle, nullptr);
    }
    return *this;
  }

  void reset() {
    if (handle != nullptr) {
      (void)hipStreamDestroy(handle);
      handle = nullptr;
    }
  }
};

struct EventHandle {
  hipEvent_t handle = nullptr;

  EventHandle() = default;
  ~EventHandle() {
    if (handle != nullptr) {
      (void)hipEventDestroy(handle);
    }
  }

  EventHandle(const EventHandle&) = delete;
  EventHandle& operator=(const EventHandle&) = delete;
};

struct GraphHandle {
  hipGraph_t handle = nullptr;

  GraphHandle() = default;
  ~GraphHandle() {
    if (handle != nullptr) {
      (void)hipGraphDestroy(handle);
    }
  }

  GraphHandle(const GraphHandle&) = delete;
  GraphHandle& operator=(const GraphHandle&) = delete;
};

struct GraphExecHandle {
  hipGraphExec_t handle = nullptr;

  GraphExecHandle() = default;
  ~GraphExecHandle() {
    if (handle != nullptr) {
      (void)hipGraphExecDestroy(handle);
    }
  }

  GraphExecHandle(const GraphExecHandle&) = delete;
  GraphExecHandle& operator=(const GraphExecHandle&) = delete;
};

template <typename T>
struct DeviceBuffer {
  T* ptr = nullptr;

  DeviceBuffer() = default;
  ~DeviceBuffer() {
    if (ptr != nullptr) {
      (void)hipFree(ptr);
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct MlpDeviceState {
  const float* x = nullptr;
  const float* target = nullptr;
  float* w1 = nullptr;
  float* b1 = nullptr;
  float* w2 = nullptr;
  float* b2 = nullptr;
  float* hidden = nullptr;
  float* pred = nullptr;
  float* dPred = nullptr;
  float* dHidden = nullptr;
};

struct MlpHostState {
  std::vector<float> x;
  std::vector<float> target;
  std::vector<float> w1;
  std::vector<float> b1;
  std::vector<float> w2;
  std::vector<float> b2;
  std::vector<float> hidden;
  std::vector<float> pred;
  std::vector<float> dPred;
  std::vector<float> dHidden;
};

struct ServingBuffers {
  const float* requests = nullptr;
  float* normalized = nullptr;
  float* hidden = nullptr;
  float* pred = nullptr;
  float* scores = nullptr;
};

struct TrainingStepStatus {
  hipError_t launchErr = hipSuccess;
  hipError_t heartbeatErr = hipSuccess;
  hipError_t stopRecordErr = hipSuccess;
};

struct ParameterCheck {
  hipError_t err = hipSuccess;
  float w1Diff = 0.0f;
  float b1Diff = 0.0f;
  float w2Diff = 0.0f;
  float b2Diff = 0.0f;

  bool within(float tolerance) const {
    return err == hipSuccess && w1Diff <= tolerance && b1Diff <= tolerance &&
           w2Diff <= tolerance && b2Diff <= tolerance;
  }
};

struct TrainingCapture {
  hipError_t beginErr = hipSuccess;
  TrainingStepStatus step;
  hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
  hipError_t endErr = hipSuccess;
  bool hasGraph = false;
  hipError_t leakErr = hipSuccess;
  float leakMs = -1.0f;
  ParameterCheck params;
};

struct PipelineErrors {
  hipError_t ingressErr = hipSuccess;
  hipError_t dispatchErr = hipSuccess;
  hipError_t joinErr = hipSuccess;
  hipError_t finalizeErr = hipSuccess;
};

struct ServingCapture {
  hipError_t beginErr = hipSuccess;
  PipelineErrors pipeline;
  hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
  hipError_t endErr = hipSuccess;
  bool hasGraph = false;
  size_t numNodes = 0;
  hipError_t execErr = hipSuccess;
  float maxDiff = 0.0f;
  bool verified = false;
};

struct EagerTrainingResult {
  hipError_t err = hipSuccess;
  float firstLoss = 0.0f;
  float lastLoss = 0.0f;
  ParameterCheck params;
  bool verified = false;
};

struct EagerServingResult {
  hipError_t err = hipSuccess;
  float maxDiff = 0.0f;
  bool verified = false;
};

__global__ void forwardLayer1Kernel(const float* __restrict__ x,
                                    const float* __restrict__ w1,
                                    const float* __restrict__ b1,
                                    float* __restrict__ hidden,
                                    int batchSize, int inputDim, int hiddenDim) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= batchSize * hiddenDim) {
    return;
  }
  const int b = idx / hiddenDim;
  const int h = idx % hiddenDim;
  float acc = b1[h];
  for (int i = 0; i < inputDim; ++i) {
    acc += x[b * inputDim + i] * w1[i * hiddenDim + h];
  }
  hidden[idx] = acc > 0.0f ? acc : 0.0f;
}

__global__ void forwardLayer2Kernel(const float* __restrict__ hidden,
                                    const float* __restrict__ w2,
                                    const float* __restrict__ b2,
                                    float* __restrict__ pred,
                                    int batchSize, int hiddenDim, int outputDim) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= batchSize * outputDim) {
    return;
  }
  const int b = idx / outputDim;
  const int o = idx % outputDim;
  float acc = b2[o];
  for (int h = 0; h < hiddenDim; ++h) {
    acc += hidden[b * hiddenDim + h] * w2[h * outputDim + o];
  }
  pred[idx] = acc;
}

__global__ void outputGradKernel(const float* __restrict__ pred,
                                 const float* __restrict__ target,
                                 float* __restrict__ dPred,
                                 int totalElements) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= totalElements) {
    return;
  }
  const float scale = 2.0f / static_cast<float>(totalElements);
  dPred[idx] = scale * (pred[idx] - target[idx]);
}

__global__ void hiddenGradKernel(const float* __restrict__ dPred,
                                 const float* __restrict__ w2,
                                 const float* __restrict__ hidden,
                                 float* __restrict__ dHidden,
                                 int batchSize, int hiddenDim, int outputDim) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= batchSize * hiddenDim) {
    return;
  }
  if (hidden[idx] <= 0.0f) {
    dHidden[idx] = 0.0f;
    return;
  }
  const int b = idx / hiddenDim;
  const int h = idx % hiddenDim;
  float acc = 0.0f;
  for (int o = 0; o < outputDim; ++o) {
    acc += dPred[b * outputDim + o] * w2[h * outputDim + o];
  }
  dHidden[idx] = acc;
}

__global__ void updateWeightsKernel(const float* __restrict__ act,
                                    const float* __restrict__ dOut,
                                    float* __restrict__ weights,
                                    int batchSize, int inDim, int outDim, float lr) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= inDim * outDim) {
    return;
  }
  const int i = idx / outDim;
  const int o = idx % outDim;
  float grad = 0.0f;
  for (int b = 0; b < batchSize; ++b) {
    grad += act[b * inDim + i] * dOut[b * outDim + o];
  }
  weights[idx] -= lr * grad;
}

__global__ void updateBiasKernel(const float* __restrict__ dOut,
                                 float* __restrict__ bias,
                                 int batchSize, int outDim, float lr) {
  const int o = blockIdx.x * blockDim.x + threadIdx.x;
  if (o >= outDim) {
    return;
  }
  float grad = 0.0f;
  for (int b = 0; b < batchSize; ++b) {
    grad += dOut[b * outDim + o];
  }
  bias[o] -= lr * grad;
}

__global__ void normalizeRequestsKernel(const float* __restrict__ requests,
                                        float* __restrict__ normalized,
                                        float scale, float bias, int count) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < count) {
    normalized[idx] = requests[idx] * scale + bias;
  }
}

__global__ void finalizeScoresKernel(const float* __restrict__ pred,
                                     float* __restrict__ scores,
                                     int numRequests, int outputDim) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= numRequests) {
    return;
  }
  float best = pred[idx * outputDim];
  for (int o = 1; o < outputDim; ++o) {
    best = fmaxf(best, pred[idx * outputDim + o]);
  }
  scores[idx] = best;
}

int gridFor(int count) {
  return (count + kBlockSize - 1) / kBlockSize;
}

const char* captureStatusToString(hipStreamCaptureStatus status) {
  switch (status) {
    case hipStreamCaptureStatusNone:
      return "None";
    case hipStreamCaptureStatusActive:
      return "Active";
    case hipStreamCaptureStatusInvalidated:
      return "Invalidated";
    default:
      return "Unknown";
  }
}

std::string formatMessage(const char* fmt, ...) {
  char buffer[kMessageBufferSize];
  va_list args;
  va_start(args, fmt);
  std::vsnprintf(buffer, sizeof(buffer), fmt, args);
  va_end(args);
  return buffer;
}

MlpHostState initHostState() {
  MlpHostState s;
  s.x.resize(kTrainBatch * kInputDim);
  s.target.resize(kTrainBatch * kOutputDim);
  s.w1.resize(kInputDim * kHiddenDim);
  s.b1.assign(kHiddenDim, 0.01f);
  s.w2.resize(kHiddenDim * kOutputDim);
  s.b2.assign(kOutputDim, 0.01f);
  s.hidden.assign(kTrainBatch * kHiddenDim, 0.0f);
  s.pred.assign(kTrainBatch * kOutputDim, 0.0f);
  s.dPred.assign(kTrainBatch * kOutputDim, 0.0f);
  s.dHidden.assign(kTrainBatch * kHiddenDim, 0.0f);

  for (size_t i = 0; i < s.x.size(); ++i) {
    s.x[i] = 0.1f * std::sin(static_cast<float>(i) * 0.13f);
  }
  for (size_t i = 0; i < s.target.size(); ++i) {
    s.target[i] = 0.5f * std::cos(static_cast<float>(i) * 0.17f);
  }
  for (size_t i = 0; i < s.w1.size(); ++i) {
    s.w1[i] = 0.05f * std::sin(static_cast<float>(i) * 0.07f);
  }
  for (size_t i = 0; i < s.w2.size(); ++i) {
    s.w2[i] = 0.05f * std::cos(static_cast<float>(i) * 0.11f);
  }
  return s;
}

float runCpuTrainingStep(MlpHostState& s) {
  for (int b = 0; b < kTrainBatch; ++b) {
    for (int h = 0; h < kHiddenDim; ++h) {
      float acc = s.b1[h];
      for (int i = 0; i < kInputDim; ++i) {
        acc += s.x[b * kInputDim + i] * s.w1[i * kHiddenDim + h];
      }
      s.hidden[b * kHiddenDim + h] = acc > 0.0f ? acc : 0.0f;
    }
  }

  float mse = 0.0f;
  const int totalOut = kTrainBatch * kOutputDim;
  for (int b = 0; b < kTrainBatch; ++b) {
    for (int o = 0; o < kOutputDim; ++o) {
      float acc = s.b2[o];
      for (int h = 0; h < kHiddenDim; ++h) {
        acc += s.hidden[b * kHiddenDim + h] * s.w2[h * kOutputDim + o];
      }
      const int idx = b * kOutputDim + o;
      s.pred[idx] = acc;
      const float diff = acc - s.target[idx];
      mse += diff * diff;
      s.dPred[idx] = (2.0f / static_cast<float>(totalOut)) * diff;
    }
  }
  mse /= static_cast<float>(totalOut);

  for (int b = 0; b < kTrainBatch; ++b) {
    for (int h = 0; h < kHiddenDim; ++h) {
      const int idx = b * kHiddenDim + h;
      if (s.hidden[idx] <= 0.0f) {
        s.dHidden[idx] = 0.0f;
        continue;
      }
      float acc = 0.0f;
      for (int o = 0; o < kOutputDim; ++o) {
        acc += s.dPred[b * kOutputDim + o] * s.w2[h * kOutputDim + o];
      }
      s.dHidden[idx] = acc;
    }
  }

  for (int h = 0; h < kHiddenDim; ++h) {
    for (int o = 0; o < kOutputDim; ++o) {
      float grad = 0.0f;
      for (int b = 0; b < kTrainBatch; ++b) {
        grad += s.hidden[b * kHiddenDim + h] * s.dPred[b * kOutputDim + o];
      }
      s.w2[h * kOutputDim + o] -= kLearningRate * grad;
    }
  }
  for (int o = 0; o < kOutputDim; ++o) {
    float grad = 0.0f;
    for (int b = 0; b < kTrainBatch; ++b) {
      grad += s.dPred[b * kOutputDim + o];
    }
    s.b2[o] -= kLearningRate * grad;
  }
  for (int i = 0; i < kInputDim; ++i) {
    for (int h = 0; h < kHiddenDim; ++h) {
      float grad = 0.0f;
      for (int b = 0; b < kTrainBatch; ++b) {
        grad += s.x[b * kInputDim + i] * s.dHidden[b * kHiddenDim + h];
      }
      s.w1[i * kHiddenDim + h] -= kLearningRate * grad;
    }
  }
  for (int h = 0; h < kHiddenDim; ++h) {
    float grad = 0.0f;
    for (int b = 0; b < kTrainBatch; ++b) {
      grad += s.dHidden[b * kHiddenDim + h];
    }
    s.b1[h] -= kLearningRate * grad;
  }
  return mse;
}

std::vector<float> computeCpuScores(const MlpHostState& s, const std::vector<float>& requests) {
  std::vector<float> scores(kNumRequests);
  std::vector<float> x(kInputDim);
  std::vector<float> hidden(kHiddenDim);
  for (int r = 0; r < kNumRequests; ++r) {
    for (int i = 0; i < kInputDim; ++i) {
      x[i] = requests[r * kInputDim + i] * kRequestScale + kRequestBias;
    }
    for (int h = 0; h < kHiddenDim; ++h) {
      float acc = s.b1[h];
      for (int i = 0; i < kInputDim; ++i) {
        acc += x[i] * s.w1[i * kHiddenDim + h];
      }
      hidden[h] = acc > 0.0f ? acc : 0.0f;
    }
    float best = 0.0f;
    for (int o = 0; o < kOutputDim; ++o) {
      float acc = s.b2[o];
      for (int h = 0; h < kHiddenDim; ++h) {
        acc += hidden[h] * s.w2[h * kOutputDim + o];
      }
      best = (o == 0) ? acc : std::fmax(best, acc);
    }
    scores[r] = best;
  }
  return scores;
}

hipError_t verifyScores(const float* dScores, const std::vector<float>& cpuScores,
                        float* maxDiffOut, bool* verifiedOut) {
  std::vector<float> hostScores(kNumRequests, 0.0f);
  const hipError_t err = hipMemcpy(hostScores.data(), dScores, kScoreBytes, hipMemcpyDeviceToHost);
  if (err != hipSuccess) {
    return err;
  }
  float maxDiff = 0.0f;
  for (int r = 0; r < kNumRequests; ++r) {
    maxDiff = std::fmax(maxDiff, std::fabs(hostScores[r] - cpuScores[r]));
  }
  *maxDiffOut = maxDiff;
  *verifiedOut = maxDiff <= kTolerance;
  return hipSuccess;
}

hipError_t maxParameterDiff(const float* device, const std::vector<float>& expected,
                            float* maxDiffOut) {
  std::vector<float> actual(expected.size());
  const hipError_t err = hipMemcpy(actual.data(), device, actual.size() * sizeof(float),
                                   hipMemcpyDeviceToHost);
  if (err != hipSuccess) {
    return err;
  }
  for (size_t i = 0; i < actual.size(); ++i) {
    const float diff = std::fabs(actual[i] - expected[i]);
    // fmax drops NaN, so map non-finite differences to infinity.
    *maxDiffOut = std::fmax(*maxDiffOut, std::isfinite(diff) ? diff : INFINITY);
  }
  return hipSuccess;
}

ParameterCheck compareParameters(const MlpDeviceState& model, const MlpHostState& expected) {
  ParameterCheck c;
  if ((c.err = maxParameterDiff(model.w1, expected.w1, &c.w1Diff)) != hipSuccess ||
      (c.err = maxParameterDiff(model.b1, expected.b1, &c.b1Diff)) != hipSuccess ||
      (c.err = maxParameterDiff(model.w2, expected.w2, &c.w2Diff)) != hipSuccess) {
    return c;
  }
  c.err = maxParameterDiff(model.b2, expected.b2, &c.b2Diff);
  return c;
}

std::string describeParameters(const ParameterCheck& c) {
  return formatMessage("readback=%s, max diff w1=%.3e b1=%.3e w2=%.3e b2=%.3e",
                       hipGetErrorName(c.err), c.w1Diff, c.b1Diff, c.w2Diff, c.b2Diff);
}

// Same-thread heartbeat query against a non-capturing stream; forbidden during Global capture.
hipError_t checkHealthMonitorHeartbeat(hipEvent_t heartbeatEv, const char* phase) {
  const hipError_t err = hipEventQuery(heartbeatEv);
  if (err == hipSuccess) {
    std::printf("[HealthMonitor] Heartbeat OK (%s)\n", phase);
  } else {
    std::printf("[HealthMonitor] Heartbeat check failed during %s: hipEventQuery -> %s (%d)\n",
                phase, hipGetErrorName(err), err);
  }
  return err;
}

TrainingStepStatus launchTrainingStep(hipStream_t stream, hipEvent_t startEv, hipEvent_t stopEv,
                                      hipEvent_t heartbeatEv, const MlpDeviceState& m,
                                      const char* phase) {
  TrainingStepStatus st;
  st.launchErr = hipEventRecord(startEv, stream);

  hipLaunchKernelGGL(forwardLayer1Kernel, dim3(gridFor(kTrainBatch * kHiddenDim)),
                     dim3(kBlockSize), 0, stream,
                     m.x, m.w1, m.b1, m.hidden, kTrainBatch, kInputDim, kHiddenDim);
  hipLaunchKernelGGL(forwardLayer2Kernel, dim3(gridFor(kTrainBatch * kOutputDim)),
                     dim3(kBlockSize), 0, stream,
                     m.hidden, m.w2, m.b2, m.pred, kTrainBatch, kHiddenDim, kOutputDim);
  const hipError_t forwardErr = hipGetLastError();

  st.heartbeatErr = checkHealthMonitorHeartbeat(heartbeatEv, phase);

  hipLaunchKernelGGL(outputGradKernel, dim3(gridFor(kTrainBatch * kOutputDim)),
                     dim3(kBlockSize), 0, stream,
                     m.pred, m.target, m.dPred, kTrainBatch * kOutputDim);
  hipLaunchKernelGGL(hiddenGradKernel, dim3(gridFor(kTrainBatch * kHiddenDim)),
                     dim3(kBlockSize), 0, stream,
                     m.dPred, m.w2, m.hidden, m.dHidden, kTrainBatch, kHiddenDim, kOutputDim);
  hipLaunchKernelGGL(updateWeightsKernel, dim3(gridFor(kHiddenDim * kOutputDim)),
                     dim3(kBlockSize), 0, stream,
                     m.hidden, m.dPred, m.w2, kTrainBatch, kHiddenDim, kOutputDim, kLearningRate);
  hipLaunchKernelGGL(updateBiasKernel, dim3(gridFor(kOutputDim)), dim3(kBlockSize), 0, stream,
                     m.dPred, m.b2, kTrainBatch, kOutputDim, kLearningRate);
  hipLaunchKernelGGL(updateWeightsKernel, dim3(gridFor(kInputDim * kHiddenDim)),
                     dim3(kBlockSize), 0, stream,
                     m.x, m.dHidden, m.w1, kTrainBatch, kInputDim, kHiddenDim, kLearningRate);
  hipLaunchKernelGGL(updateBiasKernel, dim3(gridFor(kHiddenDim)), dim3(kBlockSize), 0, stream,
                     m.dHidden, m.b1, kTrainBatch, kHiddenDim, kLearningRate);
  const hipError_t backwardErr = hipGetLastError();

  if (st.launchErr == hipSuccess) {
    st.launchErr = forwardErr != hipSuccess ? forwardErr : backwardErr;
  }
  st.stopRecordErr = hipEventRecord(stopEv, stream);
  return st;
}

TrainingCapture captureTrainingStep(hipStream_t trainStream, hipEvent_t baselineEv,
                                    hipEvent_t startEv, hipEvent_t stopEv,
                                    hipEvent_t heartbeatEv, const MlpDeviceState& model,
                                    const MlpHostState& initialParams) {
  TrainingCapture r;
  r.beginErr = hipEventRecord(baselineEv, trainStream);
  if (r.beginErr == hipSuccess) {
    r.beginErr = hipStreamSynchronize(trainStream);
  }
  if (r.beginErr == hipSuccess) {
    r.beginErr = hipStreamBeginCapture(trainStream, hipStreamCaptureModeGlobal);
  }
  if (r.beginErr != hipSuccess) {
    return r;
  }

  r.step = launchTrainingStep(trainStream, startEv, stopEv, heartbeatEv, model, "graph-capture");
  (void)hipStreamIsCapturing(trainStream, &r.status);

  GraphHandle graph;
  r.endErr = hipStreamEndCapture(trainStream, &graph.handle);
  r.hasGraph = graph.handle != nullptr;
  (void)hipGetLastError();

  // stopEv was never recorded outside capture, so a valid elapsed time proves a live GPU marker.
  (void)hipStreamSynchronize(trainStream);
  r.leakErr = hipEventElapsedTime(&r.leakMs, baselineEv, stopEv);
  (void)hipGetLastError();
  r.params = compareParameters(model, initialParams);
  return r;
}

EagerTrainingResult runEagerTraining(hipStream_t trainStream, hipEvent_t startEv,
                                     hipEvent_t stopEv, hipEvent_t heartbeatEv,
                                     const MlpDeviceState& model, MlpHostState& hostRef) {
  EagerTrainingResult r;
  for (int step = 0; step < kEagerTrainSteps; ++step) {
    const TrainingStepStatus st =
        launchTrainingStep(trainStream, startEv, stopEv, heartbeatEv, model, "eager-step");
    r.err = st.launchErr != hipSuccess   ? st.launchErr
            : st.heartbeatErr != hipSuccess ? st.heartbeatErr
                                            : st.stopRecordErr;
    if (r.err == hipSuccess) {
      r.err = hipStreamSynchronize(trainStream);
    }
    float elapsedMs = 0.0f;
    if (r.err == hipSuccess) {
      r.err = hipEventElapsedTime(&elapsedMs, startEv, stopEv);
    }
    if (r.err != hipSuccess) {
      std::printf("[Trainer] Eager step %d failed: %s (%d)\n",
                  step + 1, hipGetErrorName(r.err), r.err);
      return r;
    }
    std::printf("[Trainer] Step %d/%d completed in %.4f ms\n",
                step + 1, kEagerTrainSteps, elapsedMs);
  }

  for (int step = 0; step < kEagerTrainSteps; ++step) {
    const float loss = runCpuTrainingStep(hostRef);
    if (step == 0) {
      r.firstLoss = loss;
    }
    r.lastLoss = loss;
  }

  r.params = compareParameters(model, hostRef);
  r.err = r.params.err;
  r.verified = r.params.within(kParamTolerance) && r.lastLoss < r.firstLoss;
  return r;
}

// The worker stream is destroyed on return unless retained; its join event outlives it.
hipError_t dispatchScoringWorker(int workerId, hipEvent_t forkEv, hipEvent_t joinEv,
                                 const MlpDeviceState& model, const ServingBuffers& serving,
                                 std::vector<StreamHandle>* retained) {
  StreamHandle workerStream;
  hipError_t err = hipStreamCreateWithFlags(&workerStream.handle, hipStreamNonBlocking);
  if (err != hipSuccess) {
    return err;
  }
  err = hipStreamWaitEvent(workerStream.handle, forkEv, 0);
  if (err != hipSuccess) {
    return err;
  }

  const int firstRequest = workerId * kRequestsPerWorker;
  hipLaunchKernelGGL(forwardLayer1Kernel, dim3(gridFor(kRequestsPerWorker * kHiddenDim)),
                     dim3(kBlockSize), 0, workerStream.handle,
                     serving.normalized + firstRequest * kInputDim, model.w1, model.b1,
                     serving.hidden + firstRequest * kHiddenDim,
                     kRequestsPerWorker, kInputDim, kHiddenDim);
  hipLaunchKernelGGL(forwardLayer2Kernel, dim3(gridFor(kRequestsPerWorker * kOutputDim)),
                     dim3(kBlockSize), 0, workerStream.handle,
                     serving.hidden + firstRequest * kHiddenDim, model.w2, model.b2,
                     serving.pred + firstRequest * kOutputDim,
                     kRequestsPerWorker, kHiddenDim, kOutputDim);
  err = hipGetLastError();
  if (err != hipSuccess) {
    return err;
  }
  err = hipEventRecord(joinEv, workerStream.handle);
  if (err != hipSuccess) {
    return err;
  }

  if (retained != nullptr) {
    retained->push_back(std::move(workerStream));
  }
  return hipSuccess;
}

hipError_t enqueueServingPipeline(hipStream_t coordinator, hipEvent_t forkEv,
                                  const std::vector<EventHandle>& joinEvents,
                                  const MlpDeviceState& model, const ServingBuffers& serving,
                                  WorkerLifetime lifetime, std::vector<StreamHandle>* retained,
                                  PipelineErrors* errs) {
  hipLaunchKernelGGL(normalizeRequestsKernel, dim3(gridFor(kNumRequests * kInputDim)),
                     dim3(kBlockSize), 0, coordinator,
                     serving.requests, serving.normalized, kRequestScale, kRequestBias,
                     kNumRequests * kInputDim);
  errs->ingressErr = hipGetLastError();
  if (errs->ingressErr == hipSuccess) {
    errs->ingressErr = hipEventRecord(forkEv, coordinator);
  }
  if (errs->ingressErr != hipSuccess) {
    return errs->ingressErr;
  }

  std::vector<StreamHandle>* pool = lifetime == WorkerLifetime::kPersistent ? retained : nullptr;
  for (int w = 0; w < kNumWorkers; ++w) {
    errs->dispatchErr = dispatchScoringWorker(w, forkEv, joinEvents[w].handle, model, serving, pool);
    if (errs->dispatchErr != hipSuccess) {
      return errs->dispatchErr;
    }
  }

  for (int w = 0; w < kNumWorkers; ++w) {
    errs->joinErr = hipStreamWaitEvent(coordinator, joinEvents[w].handle, 0);
    if (errs->joinErr != hipSuccess) {
      return errs->joinErr;
    }
  }

  hipLaunchKernelGGL(finalizeScoresKernel, dim3(gridFor(kNumRequests)), dim3(kBlockSize), 0,
                     coordinator, serving.pred, serving.scores, kNumRequests, kOutputDim);
  errs->finalizeErr = hipGetLastError();
  return errs->finalizeErr;
}

bool pipelineEnqueued(const PipelineErrors& e) {
  return e.ingressErr == hipSuccess && e.dispatchErr == hipSuccess &&
         e.joinErr == hipSuccess && e.finalizeErr == hipSuccess;
}

ServingCapture captureServingPipeline(hipStream_t coordinator, hipEvent_t forkEv,
                                      const std::vector<EventHandle>& joinEvents,
                                      const MlpDeviceState& model, const ServingBuffers& serving,
                                      const std::vector<float>& cpuScores,
                                      WorkerLifetime lifetime) {
  ServingCapture r;
  std::vector<StreamHandle> retained;
  retained.reserve(kNumWorkers);

  (void)hipMemset(serving.scores, 0, kScoreBytes);
  r.beginErr = hipStreamBeginCapture(coordinator, hipStreamCaptureModeGlobal);
  if (r.beginErr != hipSuccess) {
    return r;
  }

  (void)enqueueServingPipeline(coordinator, forkEv, joinEvents, model, serving, lifetime,
                               &retained, &r.pipeline);
  (void)hipStreamIsCapturing(coordinator, &r.status);

  GraphHandle graph;
  r.endErr = hipStreamEndCapture(coordinator, &graph.handle);
  r.hasGraph = graph.handle != nullptr;
  (void)hipGetLastError();

  if (r.endErr != hipSuccess || !r.hasGraph) {
    return r;
  }

  (void)hipGraphGetNodes(graph.handle, nullptr, &r.numNodes);
  GraphExecHandle graphExec;
  r.execErr = hipGraphInstantiate(&graphExec.handle, graph.handle, nullptr, nullptr, 0);
  if (r.execErr == hipSuccess) {
    r.execErr = hipGraphLaunch(graphExec.handle, coordinator);
  }
  if (r.execErr == hipSuccess) {
    r.execErr = hipStreamSynchronize(coordinator);
  }
  if (r.execErr == hipSuccess) {
    r.execErr = verifyScores(serving.scores, cpuScores, &r.maxDiff, &r.verified);
  }
  return r;
}

EagerServingResult serveEagerRequests(hipStream_t coordinator, hipEvent_t forkEv,
                                      const std::vector<EventHandle>& joinEvents,
                                      const MlpDeviceState& model, const ServingBuffers& serving,
                                      const std::vector<float>& cpuScores) {
  EagerServingResult r;
  PipelineErrors errs;
  r.err = hipMemset(serving.scores, 0, kScoreBytes);
  if (r.err == hipSuccess) {
    r.err = enqueueServingPipeline(coordinator, forkEv, joinEvents, model, serving,
                                   WorkerLifetime::kShortLived, nullptr, &errs);
  }
  if (r.err == hipSuccess) {
    r.err = hipStreamSynchronize(coordinator);
  }
  if (r.err == hipSuccess) {
    r.err = verifyScores(serving.scores, cpuScores, &r.maxDiff, &r.verified);
  }
  return r;
}

StageVerdict classifyTraining(const TrainingCapture& r) {
  const bool invalidated = r.step.heartbeatErr == hipErrorStreamCaptureUnsupported &&
                           r.status == hipStreamCaptureStatusInvalidated &&
                           r.endErr == hipErrorStreamCaptureInvalidated && !r.hasGraph;
  if (r.beginErr != hipSuccess || !invalidated) {
    return StageVerdict::kBlocked;
  }
  if (r.step.stopRecordErr == hipErrorStreamCaptureInvalidated && r.leakErr != hipSuccess) {
    return StageVerdict::kPass;
  }
  if (r.step.stopRecordErr == hipSuccess && r.leakErr == hipSuccess) {
    return StageVerdict::kRuntimeAnomaly;
  }
  return StageVerdict::kUnexpected;
}

bool servingSucceeded(const ServingCapture& r) {
  return r.beginErr == hipSuccess && pipelineEnqueued(r.pipeline) && r.endErr == hipSuccess &&
         r.hasGraph && r.execErr == hipSuccess && r.verified;
}

StageVerdict classifyServing(const ServingCapture& control, const ServingCapture& shortLived) {
  if (!servingSucceeded(control)) {
    return StageVerdict::kBlocked;
  }
  if (servingSucceeded(shortLived)) {
    return StageVerdict::kPass;
  }
  if (shortLived.beginErr == hipSuccess && pipelineEnqueued(shortLived.pipeline) &&
      shortLived.endErr == hipErrorStreamCaptureUnjoined && !shortLived.hasGraph) {
    return StageVerdict::kRuntimeAnomaly;
  }
  return StageVerdict::kUnexpected;
}

void reportTrainingCapture(const TrainingCapture& r, StageVerdict verdict,
                           std::vector<std::string>* failures,
                           std::vector<std::string>* blockers) {
  std::printf("[ModelRefresh] Training step returned %s (%d); stream status=%s\n",
              hipGetErrorName(r.step.launchErr), r.step.launchErr,
              captureStatusToString(r.status));
  std::printf("[ModelRefresh] End capture -> %s (%d), graph=%s\n",
              hipGetErrorName(r.endErr), r.endErr, r.hasGraph ? "created" : "discarded");

  if (r.beginErr == hipSuccess) {
    const std::string params = describeParameters(r.params);
    std::printf("[ModelRefresh] Parameters vs pre-capture values: %s\n", params.c_str());
    if (!r.params.within(0.0f)) {
      failures->push_back("Training graph capture: parameters not verified unchanged after the "
                          "aborted capture (" + params + ")");
    }
  }

  switch (verdict) {
    case StageVerdict::kPass:
      std::printf("[ModelRefresh] Step stop-event record rejected with %s; no live GPU marker\n",
                  hipGetErrorName(r.step.stopRecordErr));
      break;
    case StageVerdict::kRuntimeAnomaly:
      std::printf("[RuntimeAnomaly] Step stop-event record returned hipSuccess on invalidated "
                  "capture and executed live on GPU (%.4f ms after baseline)\n", r.leakMs);
      failures->push_back(
          "Training graph capture: hipEventRecord(stepStop) returned hipSuccess after the "
          "capture was invalidated and executed a live marker on the GPU");
      break;
    case StageVerdict::kBlocked:
      std::printf("[ModelRefresh] Heartbeat query did not invalidate the capture as required\n");
      blockers->push_back(formatMessage(
          "Training graph capture: precondition not met (begin=%s, heartbeat=%s, end capture=%s)",
          hipGetErrorName(r.beginErr), hipGetErrorName(r.step.heartbeatErr),
          hipGetErrorName(r.endErr)));
      break;
    default:
      std::printf("[RuntimeAnomaly] Unexpected stop-event behavior on invalidated capture\n");
      failures->push_back(formatMessage(
          "Training graph capture: unexpected stop-event behavior on invalidated capture "
          "(record=%s, elapsed query=%s)",
          hipGetErrorName(r.step.stopRecordErr), hipGetErrorName(r.leakErr)));
      break;
  }
}

void reportShortLivedCapture(const ServingCapture& r) {
  std::printf("[RequestServer] Dispatched %d scoring workers (%s); coordinator joined worker "
              "events (%s)\n",
              kNumWorkers, hipGetErrorName(r.pipeline.dispatchErr),
              hipGetErrorName(r.pipeline.joinErr));
  std::printf("[RequestServer] End capture -> %s (%d), graph=%s\n",
              hipGetErrorName(r.endErr), r.endErr, r.hasGraph ? "created" : "discarded");
  if (r.endErr == hipErrorStreamCaptureUnjoined) {
    std::printf("[RuntimeAnomaly] Worker streams recorded their join events and exited before "
                "the coordinator joined; the join dependency was lost and capture reported "
                "unjoined work\n");
  }
}

void reportPinnedCapture(const ServingCapture& r) {
  std::printf("[RequestServer] End capture -> %s (%d), graph=%s (%zu nodes)\n",
              hipGetErrorName(r.endErr), r.endErr, r.hasGraph ? "created" : "discarded",
              r.numNodes);
  if (r.hasGraph) {
    std::printf("[RequestServer] Graph replay scored %d requests -> %s (max diff vs CPU: %.6f)\n",
                kNumRequests, r.verified ? "verified" : "MISMATCH", r.maxDiff);
  }
}

void recordServingOutcome(StageVerdict verdict, const ServingCapture& shortLived,
                          const ServingCapture& pinned, std::vector<std::string>* failures,
                          std::vector<std::string>* blockers) {
  switch (verdict) {
    case StageVerdict::kPass:
      break;
    case StageVerdict::kRuntimeAnomaly:
      failures->push_back(
          "Scoring graph capture: worker streams were destroyed after recording their join "
          "events but before the coordinator joined them; hipStreamEndCapture returned "
          "hipErrorStreamCaptureUnjoined");
      break;
    case StageVerdict::kBlocked:
      blockers->push_back(formatMessage(
          "Scoring graph capture with pinned worker pool did not succeed (end capture=%s, "
          "replay=%s, verified=%s)",
          hipGetErrorName(pinned.endErr), hipGetErrorName(pinned.execErr),
          pinned.verified ? "yes" : "no"));
      break;
    default:
      failures->push_back(formatMessage(
          "Scoring graph capture with short-lived worker streams: unexpected result "
          "(end capture=%s, replay=%s, verified=%s)",
          hipGetErrorName(shortLived.endErr), hipGetErrorName(shortLived.execErr),
          shortLived.verified ? "yes" : "no"));
      break;
  }
}

ServerOutcome reportResult(const std::vector<std::string>& failures,
                           const std::vector<std::string>& blockers) {
  if (!failures.empty()) {
    std::printf("\nRESULT: FAIL\n");
    for (const std::string& reason : failures) {
      std::printf("  Reason: %s\n", reason.c_str());
    }
    return ServerOutcome::kFail;
  }
  if (!blockers.empty()) {
    std::printf("\nRESULT: BLOCKED\n");
    for (const std::string& reason : blockers) {
      std::printf("  Reason: %s\n", reason.c_str());
    }
    return ServerOutcome::kBlocked;
  }
  std::printf("\nRESULT: PASS\n");
  return ServerOutcome::kPass;
}

}  // namespace

int main(int argc, char** argv) {
  const bool stageGiven = argc == 3 && std::strcmp(argv[1], "--stage") == 0;
  const char* stage = stageGiven ? argv[2] : "all";
  const bool runTraining = std::strcmp(stage, "training") == 0 || std::strcmp(stage, "all") == 0;
  const bool runServing = std::strcmp(stage, "serving") == 0 || std::strcmp(stage, "all") == 0;
  if ((argc != 1 && !stageGiven) || (!runTraining && !runServing)) {
    std::fprintf(stderr, "Usage: %s [--stage all|training|serving]\n", argv[0]);
    return static_cast<int>(ServerOutcome::kFail);
  }

  int deviceCount = 0;
  hipError_t err = hipGetDeviceCount(&deviceCount);
  if (err != hipSuccess || deviceCount == 0) {
    std::fprintf(stderr, "BLOCKED: no HIP device available (%s)\n", hipGetErrorName(err));
    return static_cast<int>(ServerOutcome::kBlocked);
  }

  StreamHandle trainStream;
  StreamHandle healthStream;
  StreamHandle coordinatorStream;
  EventHandle baselineEv;
  EventHandle heartbeatEv;
  EventHandle stepStartEv;
  EventHandle stepStopEv;
  EventHandle forkEv;
  std::vector<EventHandle> joinEvents(kNumWorkers);

  if ((err = hipStreamCreateWithFlags(&trainStream.handle, hipStreamNonBlocking)) != hipSuccess ||
      (err = hipStreamCreateWithFlags(&healthStream.handle, hipStreamNonBlocking)) != hipSuccess ||
      (err = hipStreamCreateWithFlags(&coordinatorStream.handle, hipStreamNonBlocking)) != hipSuccess ||
      (err = hipEventCreate(&baselineEv.handle)) != hipSuccess ||
      (err = hipEventCreate(&heartbeatEv.handle)) != hipSuccess ||
      (err = hipEventCreate(&stepStartEv.handle)) != hipSuccess ||
      (err = hipEventCreate(&stepStopEv.handle)) != hipSuccess ||
      (err = hipEventCreate(&forkEv.handle)) != hipSuccess) {
    std::fprintf(stderr, "BLOCKED: failed to create streams/events (%s)\n", hipGetErrorName(err));
    return static_cast<int>(ServerOutcome::kBlocked);
  }
  for (EventHandle& ev : joinEvents) {
    if ((err = hipEventCreate(&ev.handle)) != hipSuccess) {
      std::fprintf(stderr, "BLOCKED: failed to create join event (%s)\n", hipGetErrorName(err));
      return static_cast<int>(ServerOutcome::kBlocked);
    }
  }

  MlpHostState hostRef = initHostState();
  std::vector<float> hostRequests(static_cast<size_t>(kNumRequests) * kInputDim);
  for (size_t i = 0; i < hostRequests.size(); ++i) {
    hostRequests[i] = 0.2f * std::sin(static_cast<float>(i) * 0.029f);
  }

  DeviceBuffer<float> dX;
  DeviceBuffer<float> dTarget;
  DeviceBuffer<float> dW1;
  DeviceBuffer<float> dB1;
  DeviceBuffer<float> dW2;
  DeviceBuffer<float> dB2;
  DeviceBuffer<float> dHidden;
  DeviceBuffer<float> dPred;
  DeviceBuffer<float> dDPred;
  DeviceBuffer<float> dDHidden;
  DeviceBuffer<float> dRequests;
  DeviceBuffer<float> dNormalized;
  DeviceBuffer<float> dServeHidden;
  DeviceBuffer<float> dServePred;
  DeviceBuffer<float> dScores;

  const auto allocAndCopy = [](DeviceBuffer<float>& buf, const std::vector<float>& src) {
    const size_t bytes = src.size() * sizeof(float);
    const hipError_t e = hipMalloc(&buf.ptr, bytes);
    return e != hipSuccess ? e : hipMemcpy(buf.ptr, src.data(), bytes, hipMemcpyHostToDevice);
  };

  if ((err = allocAndCopy(dX, hostRef.x)) != hipSuccess ||
      (err = allocAndCopy(dTarget, hostRef.target)) != hipSuccess ||
      (err = allocAndCopy(dW1, hostRef.w1)) != hipSuccess ||
      (err = allocAndCopy(dB1, hostRef.b1)) != hipSuccess ||
      (err = allocAndCopy(dW2, hostRef.w2)) != hipSuccess ||
      (err = allocAndCopy(dB2, hostRef.b2)) != hipSuccess ||
      (err = hipMalloc(&dHidden.ptr, hostRef.hidden.size() * sizeof(float))) != hipSuccess ||
      (err = hipMalloc(&dPred.ptr, hostRef.pred.size() * sizeof(float))) != hipSuccess ||
      (err = hipMalloc(&dDPred.ptr, hostRef.dPred.size() * sizeof(float))) != hipSuccess ||
      (err = hipMalloc(&dDHidden.ptr, hostRef.dHidden.size() * sizeof(float))) != hipSuccess ||
      (err = allocAndCopy(dRequests, hostRequests)) != hipSuccess ||
      (err = hipMalloc(&dNormalized.ptr, kRequestBytes)) != hipSuccess ||
      (err = hipMalloc(&dServeHidden.ptr, kServeHiddenBytes)) != hipSuccess ||
      (err = hipMalloc(&dServePred.ptr, kServePredBytes)) != hipSuccess ||
      (err = hipMalloc(&dScores.ptr, kScoreBytes)) != hipSuccess ||
      (err = hipEventRecord(heartbeatEv.handle, healthStream.handle)) != hipSuccess ||
      (err = hipStreamSynchronize(healthStream.handle)) != hipSuccess) {
    std::fprintf(stderr, "BLOCKED: failed to initialize server state (%s)\n", hipGetErrorName(err));
    return static_cast<int>(ServerOutcome::kBlocked);
  }

  const MlpDeviceState model{
      dX.ptr, dTarget.ptr, dW1.ptr, dB1.ptr, dW2.ptr,
      dB2.ptr, dHidden.ptr, dPred.ptr, dDPred.ptr, dDHidden.ptr,
  };
  const ServingBuffers serving{
      dRequests.ptr, dNormalized.ptr, dServeHidden.ptr, dServePred.ptr, dScores.ptr,
  };
  std::vector<std::string> failures;
  std::vector<std::string> blockers;

  std::printf("[OnlineLearningServer] Starting: MLP %d -> %d -> %d (train batch %d, lr %.3f), "
              "%d requests per batch across %d scoring workers\n",
              kInputDim, kHiddenDim, kOutputDim, kTrainBatch, kLearningRate,
              kNumRequests, kNumWorkers);

  if (runTraining) {
    std::printf("\n[ModelRefresh] Beginning Global capture of MLP training step on trainStream...\n");
    const TrainingCapture trainCapture = captureTrainingStep(
        trainStream.handle, baselineEv.handle, stepStartEv.handle, stepStopEv.handle,
        heartbeatEv.handle, model, hostRef);
    reportTrainingCapture(trainCapture, classifyTraining(trainCapture), &failures, &blockers);

    std::printf("\n[Trainer] Training graph aborted; falling back to eager execution for %d steps\n",
                kEagerTrainSteps);
    const EagerTrainingResult eagerTraining = runEagerTraining(
        trainStream.handle, stepStartEv.handle, stepStopEv.handle, heartbeatEv.handle,
        model, hostRef);
    const std::string eagerParams = describeParameters(eagerTraining.params);
    std::printf("[Trainer] Eager training summary: loss %.6f -> %.6f (vs CPU: %s)\n",
                eagerTraining.firstLoss, eagerTraining.lastLoss, eagerParams.c_str());
    if (eagerTraining.err != hipSuccess || !eagerTraining.verified) {
      failures.push_back(formatMessage(
          "Eager training fallback: %s, loss %.6f -> %.6f, vs CPU: %s",
          hipGetErrorName(eagerTraining.err), eagerTraining.firstLoss, eagerTraining.lastLoss,
          eagerParams.c_str()));
    }
    std::printf("\n[Summary] Model refresh completed in eager mode (loss %.6f -> %.6f)\n",
                eagerTraining.firstLoss, eagerTraining.lastLoss);
  }

  if (runServing) {
    const std::vector<float> cpuScores = computeCpuScores(hostRef, hostRequests);

    std::printf("\n[RequestServer] Beginning Global capture of scoring graph on coordinatorStream "
                "(short-lived worker streams)...\n");
    const ServingCapture shortLived = captureServingPipeline(
        coordinatorStream.handle, forkEv.handle, joinEvents, model, serving, cpuScores,
        WorkerLifetime::kShortLived);
    reportShortLivedCapture(shortLived);

    std::printf("\n[RequestServer] %s; serving current batch in eager mode\n",
                shortLived.hasGraph ? "Cross-checking scoring graph" : "Scoring graph unavailable");
    const EagerServingResult eagerServing = serveEagerRequests(
        coordinatorStream.handle, forkEv.handle, joinEvents, model, serving, cpuScores);
    std::printf("[RequestServer] Eager batch scored %d requests -> %s (max diff vs CPU: %.6f)\n",
                kNumRequests, eagerServing.err == hipSuccess && eagerServing.verified
                                  ? "verified" : "FAILED",
                eagerServing.maxDiff);
    if (eagerServing.err != hipSuccess || !eagerServing.verified) {
      failures.push_back(formatMessage("Eager serving fallback: %s, max diff vs CPU %.6f",
                                       hipGetErrorName(eagerServing.err), eagerServing.maxDiff));
    }

    std::printf("\n[RequestServer] Rebuilding scoring graph with pinned worker pool "
                "(streams held until capture ends)...\n");
    const ServingCapture pinned = captureServingPipeline(
        coordinatorStream.handle, forkEv.handle, joinEvents, model, serving, cpuScores,
        WorkerLifetime::kPersistent);
    reportPinnedCapture(pinned);
    recordServingOutcome(classifyServing(pinned, shortLived), shortLived, pinned,
                         &failures, &blockers);
    std::printf("\n[Summary] Request serving completed in eager mode; pinned-pool scoring graph %s\n",
                servingSucceeded(pinned) ? "ready" : "unavailable");
  }

  return static_cast<int>(reportResult(failures, blockers));
}

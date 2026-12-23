// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr size_t kLoaderBytes = 16 * 1024 * 1024;
constexpr uint8_t kExpectedByte = 0x5A;

enum class ProbeOutcome {
  kPass = 0,
  kFail = 1,
  kBlocked = 2,
};

struct DeviceBuffer {
  void* ptr = nullptr;

  DeviceBuffer() = default;
  ~DeviceBuffer() {
    if (ptr != nullptr) {
      (void)hipFree(ptr);
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct StreamHandle {
  hipStream_t handle = nullptr;

  StreamHandle() = default;
  ~StreamHandle() {
    if (handle != nullptr) {
      (void)hipStreamDestroy(handle);
    }
  }

  StreamHandle(const StreamHandle&) = delete;
  StreamHandle& operator=(const StreamHandle&) = delete;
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

struct CaptureRunResult {
  hipError_t loaderWorkErr = hipSuccess;
  hipError_t recordErr = hipSuccess;
  hipError_t beginErr = hipSuccess;
  hipError_t waitErr = hipSuccess;
  hipError_t isCapturingErr = hipSuccess;
  hipStreamCaptureStatus captureStatus = hipStreamCaptureStatusNone;
  hipError_t endErr = hipSuccess;
  bool hasGraph = false;
  size_t totalNodes = 0;
  size_t waitEventNodes = 0;
  bool verifiedLaunch = false;
  hipError_t launchErr = hipSuccess;
  bool orderingOk = false;
};

bool inspectGraph(hipGraph_t graph, size_t* totalNodes, size_t* waitEventNodes) {
  *totalNodes = 0;
  *waitEventNodes = 0;
  if (graph == nullptr) {
    return true;
  }

  size_t numNodes = 0;
  if (hipGraphGetNodes(graph, nullptr, &numNodes) != hipSuccess) {
    return false;
  }
  *totalNodes = numNodes;
  if (numNodes == 0) {
    return true;
  }

  std::vector<hipGraphNode_t> nodes(numNodes);
  if (hipGraphGetNodes(graph, nodes.data(), &numNodes) != hipSuccess) {
    return false;
  }

  for (hipGraphNode_t node : nodes) {
    hipGraphNodeType type{};
    if (hipGraphNodeGetType(node, &type) != hipSuccess) {
      return false;
    }
    if (type == hipGraphNodeTypeWaitEvent) {
      ++(*waitEventNodes);
    }
  }
  return true;
}

bool verifyControlGraphLaunch(hipGraph_t graph, hipStream_t streamL, hipStream_t streamD,
                              hipEvent_t loadedEv, void* dLoaderBuf, void* dGraphBuf,
                              size_t bytes, hipError_t* outErr) {
  *outErr = hipSuccess;
  if ((*outErr = hipStreamSynchronize(streamL)) != hipSuccess ||
      (*outErr = hipMemset(dLoaderBuf, 0, bytes)) != hipSuccess ||
      (*outErr = hipMemset(dGraphBuf, 0, bytes)) != hipSuccess) {
    return false;
  }

  GraphExecHandle graphExec;
  if ((*outErr = hipGraphInstantiate(&graphExec.handle, graph, nullptr, nullptr, 0)) !=
      hipSuccess) {
    return false;
  }

  if ((*outErr = hipMemsetAsync(dLoaderBuf, kExpectedByte, bytes, streamL)) != hipSuccess ||
      (*outErr = hipEventRecord(loadedEv, streamL)) != hipSuccess ||
      (*outErr = hipGraphLaunch(graphExec.handle, streamD)) != hipSuccess ||
      (*outErr = hipStreamSynchronize(streamD)) != hipSuccess) {
    return false;
  }

  uint8_t firstByte = 0;
  uint8_t lastByte = 0;
  const auto* dGraphBytes = static_cast<const uint8_t*>(dGraphBuf);
  if ((*outErr = hipMemcpy(&firstByte, dGraphBytes, 1, hipMemcpyDeviceToHost)) != hipSuccess ||
      (*outErr = hipMemcpy(&lastByte, dGraphBytes + bytes - 1, 1, hipMemcpyDeviceToHost)) !=
          hipSuccess) {
    return false;
  }

  return firstByte == kExpectedByte && lastByte == kExpectedByte;
}

CaptureRunResult runWaitOutsideCapture(hipStream_t streamL, hipStream_t streamD,
                                       hipEvent_t loadedEv, void* dLoaderBuf, void* dGraphBuf,
                                       size_t bytes, unsigned int waitFlags,
                                       bool launchAndVerify) {
  CaptureRunResult result;

  result.loaderWorkErr = hipMemsetAsync(dLoaderBuf, kExpectedByte, bytes, streamL);
  if (result.loaderWorkErr != hipSuccess) {
    return result;
  }

  result.recordErr = hipEventRecord(loadedEv, streamL);
  if (result.recordErr != hipSuccess) {
    return result;
  }

  result.beginErr = hipStreamBeginCapture(streamD, hipStreamCaptureModeGlobal);
  if (result.beginErr != hipSuccess) {
    return result;
  }

  result.waitErr = hipStreamWaitEvent(streamD, loadedEv, waitFlags);
  if (result.waitErr == hipSuccess && launchAndVerify) {
    (void)hipMemcpyAsync(dGraphBuf, dLoaderBuf, bytes, hipMemcpyDeviceToDevice, streamD);
  }
  result.isCapturingErr = hipStreamIsCapturing(streamD, &result.captureStatus);

  GraphHandle graph;
  result.endErr = hipStreamEndCapture(streamD, &graph.handle);
  result.hasGraph = (graph.handle != nullptr);

  if (result.hasGraph) {
    (void)inspectGraph(graph.handle, &result.totalNodes, &result.waitEventNodes);
    if (launchAndVerify) {
      result.verifiedLaunch = true;
      result.orderingOk = verifyControlGraphLaunch(graph.handle, streamL, streamD, loadedEv,
                                                   dLoaderBuf, dGraphBuf, bytes,
                                                   &result.launchErr);
    }
  }

  (void)hipStreamSynchronize(streamL);
  return result;
}

void printRunResult(const char* label, const CaptureRunResult& r) {
  std::printf("[%s]\n", label);
  std::printf("  hipMemsetAsync(L):        %s (%d)\n", hipGetErrorName(r.loaderWorkErr),
              r.loaderWorkErr);
  std::printf("  hipEventRecord(L):        %s (%d)\n", hipGetErrorName(r.recordErr), r.recordErr);
  std::printf("  hipStreamBeginCapture(D): %s (%d)\n", hipGetErrorName(r.beginErr), r.beginErr);
  std::printf("  hipStreamWaitEvent(D):    %s (%d)\n", hipGetErrorName(r.waitErr), r.waitErr);
  std::printf("  hipStreamIsCapturing(D):  %s (%d), status=%s\n",
              hipGetErrorName(r.isCapturingErr), r.isCapturingErr,
              captureStatusToString(r.captureStatus));
  std::printf("  hipStreamEndCapture(D):   %s (%d), graph=%s, totalNodes=%zu, waitEventNodes=%zu\n",
              hipGetErrorName(r.endErr), r.endErr, r.hasGraph ? "non-null" : "null",
              r.totalNodes, r.waitEventNodes);
  if (r.verifiedLaunch) {
    std::printf("  controlGraphLaunch:       %s (%d), orderingOk=%s\n",
                hipGetErrorName(r.launchErr), r.launchErr, r.orderingOk ? "true" : "false");
  }
}

}  // namespace

int main() {
  int deviceCount = 0;
  hipError_t err = hipGetDeviceCount(&deviceCount);
  if (err != hipSuccess || deviceCount == 0) {
    std::fprintf(stderr, "BLOCKED: no HIP device available (%s)\n", hipGetErrorName(err));
    return static_cast<int>(ProbeOutcome::kBlocked);
  }

  StreamHandle streamL;
  StreamHandle streamD;
  EventHandle controlEv;
  EventHandle caseAEv;
  DeviceBuffer dLoaderBuf;
  DeviceBuffer dGraphBuf;

  if ((err = hipStreamCreateWithFlags(&streamL.handle, hipStreamNonBlocking)) != hipSuccess ||
      (err = hipStreamCreateWithFlags(&streamD.handle, hipStreamNonBlocking)) != hipSuccess ||
      (err = hipEventCreate(&controlEv.handle)) != hipSuccess ||
      (err = hipEventCreate(&caseAEv.handle)) != hipSuccess ||
      (err = hipMalloc(&dLoaderBuf.ptr, kLoaderBytes)) != hipSuccess ||
      (err = hipMalloc(&dGraphBuf.ptr, kLoaderBytes)) != hipSuccess) {
    std::fprintf(stderr, "BLOCKED: failed to create streams/events/buffers (%s)\n",
                 hipGetErrorName(err));
    return static_cast<int>(ProbeOutcome::kBlocked);
  }

  const CaptureRunResult control = runWaitOutsideCapture(
      streamL.handle, streamD.handle, controlEv.handle, dLoaderBuf.ptr, dGraphBuf.ptr,
      kLoaderBytes, hipEventWaitExternal, /*launchAndVerify=*/true);
  printRunResult("Control (hipEventWaitExternal)", control);

  const bool controlOk =
      control.loaderWorkErr == hipSuccess &&
      control.recordErr == hipSuccess &&
      control.beginErr == hipSuccess &&
      control.waitErr == hipSuccess &&
      control.isCapturingErr == hipSuccess &&
      control.captureStatus == hipStreamCaptureStatusActive &&
      control.endErr == hipSuccess &&
      control.hasGraph &&
      control.waitEventNodes == 1 &&
      control.verifiedLaunch &&
      control.launchErr == hipSuccess &&
      control.orderingOk;

  if (!controlOk) {
    std::printf("RESULT: BLOCKED (control with hipEventWaitExternal failed)\n");
    return static_cast<int>(ProbeOutcome::kBlocked);
  }

  const CaptureRunResult caseA = runWaitOutsideCapture(
      streamL.handle, streamD.handle, caseAEv.handle, dLoaderBuf.ptr, dGraphBuf.ptr,
      kLoaderBytes, 0, /*launchAndVerify=*/false);
  printRunResult("Case A (flags = 0)", caseA);

  const bool caseAPass =
      caseA.loaderWorkErr == hipSuccess &&
      caseA.recordErr == hipSuccess &&
      caseA.beginErr == hipSuccess &&
      caseA.waitErr == hipErrorStreamCaptureIsolation &&
      caseA.isCapturingErr == hipSuccess &&
      caseA.captureStatus == hipStreamCaptureStatusInvalidated &&
      caseA.endErr == hipErrorStreamCaptureInvalidated &&
      !caseA.hasGraph;

  if (caseAPass) {
    std::printf("RESULT: PASS\n");
    return static_cast<int>(ProbeOutcome::kPass);
  }

  const bool caseAPredictedFail =
      caseA.loaderWorkErr == hipSuccess &&
      caseA.recordErr == hipSuccess &&
      caseA.beginErr == hipSuccess &&
      caseA.waitErr == hipSuccess &&
      caseA.isCapturingErr == hipSuccess &&
      caseA.captureStatus == hipStreamCaptureStatusActive &&
      caseA.endErr == hipSuccess &&
      caseA.hasGraph &&
      caseA.waitEventNodes == 0;

  if (caseAPredictedFail) {
    std::printf("RESULT: FAIL (predicted HIP behavior: wait returned hipSuccess, stream stayed "
                "Active, graph has no wait-event dependency on loader)\n");
    return static_cast<int>(ProbeOutcome::kFail);
  }

  std::printf("RESULT: FAIL (unexpected behavior)\n");
  return static_cast<int>(ProbeOutcome::kFail);
}

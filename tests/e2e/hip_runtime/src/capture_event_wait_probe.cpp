// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

enum class ProbeOutcome {
  kPass = 0,
  kFail = 1,
  kBlocked = 2,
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
  hipError_t recordErr = hipSuccess;
  hipError_t beginErr = hipSuccess;
  hipError_t waitErr = hipSuccess;
  hipError_t isCapturingErr = hipSuccess;
  hipStreamCaptureStatus captureStatus = hipStreamCaptureStatusNone;
  hipError_t endErr = hipSuccess;
  bool hasGraph = false;
  size_t totalNodes = 0;
  size_t waitEventNodes = 0;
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

CaptureRunResult runWaitOutsideCapture(hipStream_t streamL, hipStream_t streamD,
                                       hipEvent_t loadedEv, unsigned int waitFlags) {
  CaptureRunResult result;

  result.recordErr = hipEventRecord(loadedEv, streamL);
  if (result.recordErr != hipSuccess) {
    return result;
  }

  result.beginErr = hipStreamBeginCapture(streamD, hipStreamCaptureModeGlobal);
  if (result.beginErr != hipSuccess) {
    return result;
  }

  result.waitErr = hipStreamWaitEvent(streamD, loadedEv, waitFlags);
  result.isCapturingErr = hipStreamIsCapturing(streamD, &result.captureStatus);

  GraphHandle graph;
  result.endErr = hipStreamEndCapture(streamD, &graph.handle);
  result.hasGraph = (graph.handle != nullptr);

  if (result.hasGraph) {
    (void)inspectGraph(graph.handle, &result.totalNodes, &result.waitEventNodes);
  }

  return result;
}

void printRunResult(const char* label, const CaptureRunResult& r) {
  std::printf("[%s]\n", label);
  std::printf("  hipEventRecord(L):        %s (%d)\n", hipGetErrorName(r.recordErr), r.recordErr);
  std::printf("  hipStreamBeginCapture(D): %s (%d)\n", hipGetErrorName(r.beginErr), r.beginErr);
  std::printf("  hipStreamWaitEvent(D):    %s (%d)\n", hipGetErrorName(r.waitErr), r.waitErr);
  std::printf("  hipStreamIsCapturing(D):  %s (%d), status=%s\n",
              hipGetErrorName(r.isCapturingErr), r.isCapturingErr,
              captureStatusToString(r.captureStatus));
  std::printf("  hipStreamEndCapture(D):   %s (%d), graph=%s, totalNodes=%zu, waitEventNodes=%zu\n",
              hipGetErrorName(r.endErr), r.endErr, r.hasGraph ? "non-null" : "null",
              r.totalNodes, r.waitEventNodes);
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
  EventHandle loadedEv;

  if ((err = hipStreamCreateWithFlags(&streamL.handle, hipStreamNonBlocking)) != hipSuccess ||
      (err = hipStreamCreateWithFlags(&streamD.handle, hipStreamNonBlocking)) != hipSuccess ||
      (err = hipEventCreate(&loadedEv.handle)) != hipSuccess) {
    std::fprintf(stderr, "BLOCKED: failed to create streams/event (%s)\n", hipGetErrorName(err));
    return static_cast<int>(ProbeOutcome::kBlocked);
  }

  const CaptureRunResult control =
      runWaitOutsideCapture(streamL.handle, streamD.handle, loadedEv.handle, hipEventWaitExternal);
  printRunResult("Control (hipEventWaitExternal)", control);

  const bool controlOk =
      control.recordErr == hipSuccess &&
      control.beginErr == hipSuccess &&
      control.waitErr == hipSuccess &&
      control.isCapturingErr == hipSuccess &&
      control.captureStatus == hipStreamCaptureStatusActive &&
      control.endErr == hipSuccess &&
      control.hasGraph &&
      control.waitEventNodes == 1;

  if (!controlOk) {
    std::printf("RESULT: BLOCKED (control with hipEventWaitExternal failed)\n");
    return static_cast<int>(ProbeOutcome::kBlocked);
  }

  const CaptureRunResult caseA =
      runWaitOutsideCapture(streamL.handle, streamD.handle, loadedEv.handle, 0);
  printRunResult("Case A (flags = 0)", caseA);

  const bool caseAPass =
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

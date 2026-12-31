// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <future>
#include <thread>
#include <vector>

namespace {

constexpr int kNumElements = 1 << 18;
constexpr int kBlockSize = 256;
constexpr int kTransformRounds = 64;
constexpr int kDefaultCaptures = 10;
constexpr int kDefaultLaunchesPerCapture = 100;
constexpr int kMaxCount = 1000000;
constexpr int kReportEvery = 1;
constexpr size_t kExpectedKernelNodes = 4;
constexpr size_t kBufferBytes = static_cast<size_t>(kNumElements) * sizeof(uint32_t);
constexpr auto kHangTimeout = std::chrono::milliseconds(5000);
constexpr auto kPollInterval = std::chrono::microseconds(100);

constexpr uint32_t kHashMul = 2654435761u;
constexpr uint32_t kLcgMul = 1664525u;
constexpr uint32_t kLcgAdd = 1013904223u;
constexpr uint32_t kSideMul = 3u;
constexpr uint32_t kSeedStride = 0x9E3779B9u;

enum class TestOutcome {
  kPass = 0,
  kFail = 1,
  kBlocked = 2,
};

enum class WaitStatus {
  kCompleted,
  kError,
  kHung,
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

struct DeviceBuffer {
  uint32_t* ptr = nullptr;

  DeviceBuffer() = default;
  ~DeviceBuffer() {
    if (ptr != nullptr) {
      (void)hipFree(ptr);
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct PipelineBuffers {
  uint32_t* input = nullptr;
  uint32_t* transformed = nullptr;
  uint32_t* side = nullptr;
  uint32_t* output = nullptr;
};

struct StepError {
  const char* step = nullptr;
  hipError_t err = hipSuccess;
};

struct GraphShape {
  size_t kernelNodes = 0;
  bool transformAfterProduce = false;
  bool sideAfterProduce = false;
  bool combineAfterTransform = false;
  bool combineAfterSide = false;
};

struct CaptureBuild {
  StepError capErr;
  hipGraph_t graph = nullptr;
  hipStreamCaptureStatus secondaryStatus = hipStreamCaptureStatusNone;
  GraphShape shape;
  hipGraphExec_t exec = nullptr;
  hipError_t instErr = hipSuccess;
};

__host__ __device__ inline uint32_t seedValue(uint32_t idx, uint32_t seed) {
  return (idx ^ seed) * kHashMul;
}

__global__ void produceInputKernel(uint32_t* __restrict__ input, uint32_t seed, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    input[idx] = seedValue(static_cast<uint32_t>(idx), seed);
  }
}

__global__ void transformKernel(const uint32_t* __restrict__ input,
                                uint32_t* __restrict__ transformed, int rounds, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    uint32_t v = input[idx];
    for (int r = 0; r < rounds; ++r) {
      v = v * kLcgMul + kLcgAdd;
    }
    transformed[idx] = v;
  }
}

__global__ void sideKernel(const uint32_t* __restrict__ input, uint32_t* __restrict__ side,
                           uint32_t seed, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    side[idx] = input[idx] * kSideMul + seed;
  }
}

__global__ void combineKernel(const uint32_t* __restrict__ transformed,
                              const uint32_t* __restrict__ side,
                              uint32_t* __restrict__ output, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    output[idx] = transformed[idx] ^ side[idx];
  }
}

int gridFor(int count) {
  return (count + kBlockSize - 1) / kBlockSize;
}

uint32_t captureSeed(int capture) {
  return static_cast<uint32_t>(capture + 1) * kSeedStride;
}

uint32_t referenceValue(uint32_t idx, uint32_t seed) {
  const uint32_t input = seedValue(idx, seed);
  uint32_t transformed = input;
  for (int r = 0; r < kTransformRounds; ++r) {
    transformed = transformed * kLcgMul + kLcgAdd;
  }
  return transformed ^ (input * kSideMul + seed);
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

int reportFailure(const char* fmt, ...) {
  std::printf("\nRESULT: FAIL\n  Reason: ");
  va_list args;
  va_start(args, fmt);
  std::vprintf(fmt, args);
  va_end(args);
  std::printf("\n");
  std::fflush(stdout);
  return static_cast<int>(TestOutcome::kFail);
}

int reportBlocked(const char* what, hipError_t err) {
  std::printf("\nRESULT: BLOCKED\n  Reason: %s failed: %s (%d)\n", what, hipGetErrorName(err), err);
  std::fflush(stdout);
  return static_cast<int>(TestOutcome::kBlocked);
}

bool recordStep(StepError* out, const char* step, hipError_t err) {
  if (err != hipSuccess && out->err == hipSuccess) {
    out->step = step;
    out->err = err;
  }
  return err == hipSuccess;
}

StepError enqueueForkJoin(hipStream_t origin, hipStream_t secondary, hipEvent_t forkEv,
                          hipEvent_t joinEv, const PipelineBuffers& b, uint32_t seed,
                          hipStreamCaptureStatus* secondaryStatus) {
  StepError e;
  const dim3 grid(gridFor(kNumElements));
  const dim3 block(kBlockSize);

  hipLaunchKernelGGL(produceInputKernel, grid, block, 0, origin, b.input, seed, kNumElements);
  if (!recordStep(&e, "produce kernel (origin)", hipGetLastError()) ||
      !recordStep(&e, "hipEventRecord(fork, origin)", hipEventRecord(forkEv, origin)) ||
      !recordStep(&e, "hipStreamWaitEvent(secondary, fork)",
                  hipStreamWaitEvent(secondary, forkEv, 0)) ||
      !recordStep(&e, "hipStreamIsCapturing(secondary)",
                  hipStreamIsCapturing(secondary, secondaryStatus))) {
    return e;
  }

  hipLaunchKernelGGL(transformKernel, grid, block, 0, secondary,
                     b.input, b.transformed, kTransformRounds, kNumElements);
  hipLaunchKernelGGL(sideKernel, grid, block, 0, origin, b.input, b.side, seed, kNumElements);
  if (!recordStep(&e, "transform/side kernels", hipGetLastError()) ||
      !recordStep(&e, "hipEventRecord(join, secondary)", hipEventRecord(joinEv, secondary)) ||
      !recordStep(&e, "hipStreamWaitEvent(origin, join)", hipStreamWaitEvent(origin, joinEv, 0))) {
    return e;
  }

  hipLaunchKernelGGL(combineKernel, grid, block, 0, origin,
                     b.transformed, b.side, b.output, kNumElements);
  (void)recordStep(&e, "combine kernel (origin)", hipGetLastError());
  return e;
}

StepError captureForkJoin(hipStream_t origin, hipStream_t secondary, hipEvent_t forkEv,
                          hipEvent_t joinEv, const PipelineBuffers& b, uint32_t seed,
                          hipGraph_t* graph, hipStreamCaptureStatus* secondaryStatus) {
  StepError e;
  if (!recordStep(&e, "hipStreamBeginCapture(origin)",
                  hipStreamBeginCapture(origin, hipStreamCaptureModeGlobal))) {
    return e;
  }
  e = enqueueForkJoin(origin, secondary, forkEv, joinEv, b, seed, secondaryStatus);
  (void)recordStep(&e, "hipStreamEndCapture(origin)", hipStreamEndCapture(origin, graph));
  (void)hipGetLastError();
  return e;
}

bool dependsOn(hipGraphNode_t node, hipGraphNode_t ancestor) {
  std::deque<hipGraphNode_t> pending{node};
  std::vector<hipGraphNode_t> visited;
  while (!pending.empty()) {
    hipGraphNode_t current = pending.front();
    pending.pop_front();
    size_t numDeps = 0;
    if (hipGraphNodeGetDependencies(current, nullptr, &numDeps) != hipSuccess || numDeps == 0) {
      continue;
    }
    std::vector<hipGraphNode_t> deps(numDeps);
    if (hipGraphNodeGetDependencies(current, deps.data(), &numDeps) != hipSuccess) {
      continue;
    }
    for (hipGraphNode_t dep : deps) {
      if (dep == ancestor) {
        return true;
      }
      if (std::find(visited.begin(), visited.end(), dep) == visited.end()) {
        visited.push_back(dep);
        pending.push_back(dep);
      }
    }
  }
  return false;
}

GraphShape inspectGraph(hipGraph_t graph) {
  GraphShape shape;
  size_t numNodes = 0;
  if (hipGraphGetNodes(graph, nullptr, &numNodes) != hipSuccess || numNodes == 0) {
    return shape;
  }
  std::vector<hipGraphNode_t> nodes(numNodes);
  if (hipGraphGetNodes(graph, nodes.data(), &numNodes) != hipSuccess) {
    return shape;
  }

  hipGraphNode_t produceNode = nullptr;
  hipGraphNode_t transformNode = nullptr;
  hipGraphNode_t sideNode = nullptr;
  hipGraphNode_t combineNode = nullptr;
  for (hipGraphNode_t node : nodes) {
    hipGraphNodeType type{};
    if (hipGraphNodeGetType(node, &type) != hipSuccess || type != hipGraphNodeTypeKernel) {
      continue;
    }
    ++shape.kernelNodes;
    hipKernelNodeParams params{};
    if (hipGraphKernelNodeGetParams(node, &params) != hipSuccess) {
      continue;
    }
    if (params.func == reinterpret_cast<void*>(produceInputKernel)) {
      produceNode = node;
    } else if (params.func == reinterpret_cast<void*>(transformKernel)) {
      transformNode = node;
    } else if (params.func == reinterpret_cast<void*>(sideKernel)) {
      sideNode = node;
    } else if (params.func == reinterpret_cast<void*>(combineKernel)) {
      combineNode = node;
    }
  }

  if (produceNode != nullptr) {
    shape.transformAfterProduce = transformNode != nullptr && dependsOn(transformNode, produceNode);
    shape.sideAfterProduce = sideNode != nullptr && dependsOn(sideNode, produceNode);
  }
  if (combineNode != nullptr) {
    shape.combineAfterTransform = transformNode != nullptr && dependsOn(combineNode, transformNode);
    shape.combineAfterSide = sideNode != nullptr && dependsOn(combineNode, sideNode);
  }
  return shape;
}

CaptureBuild buildGraph(hipStream_t origin, hipStream_t secondary, hipEvent_t forkEv,
                        hipEvent_t joinEv, const PipelineBuffers& buffers, uint32_t seed) {
  CaptureBuild r;
  r.capErr = captureForkJoin(origin, secondary, forkEv, joinEv, buffers, seed, &r.graph,
                             &r.secondaryStatus);
  if (r.capErr.err != hipSuccess || r.graph == nullptr) {
    return r;
  }
  r.shape = inspectGraph(r.graph);
  r.instErr = hipGraphInstantiate(&r.exec, r.graph, nullptr, nullptr, 0);
  return r;
}

WaitStatus waitWithWatchdog(hipStream_t stream, double* elapsedMs, hipError_t* errOut) {
  const auto start = std::chrono::steady_clock::now();
  while (true) {
    const hipError_t status = hipStreamQuery(stream);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    *elapsedMs = std::chrono::duration<double, std::milli>(elapsed).count();
    if (status == hipSuccess) {
      return WaitStatus::kCompleted;
    }
    if (status != hipErrorNotReady) {
      *errOut = status;
      return WaitStatus::kError;
    }
    if (elapsed > kHangTimeout) {
      return WaitStatus::kHung;
    }
    std::this_thread::sleep_for(kPollInterval);
  }
}

int findMismatch(const std::vector<uint32_t>& got, const std::vector<uint32_t>& expected) {
  for (int i = 0; i < kNumElements; ++i) {
    if (got[i] != expected[i]) {
      return i;
    }
  }
  return -1;
}

bool parsePositive(const char* text, int* out) {
  char* end = nullptr;
  const long value = std::strtol(text, &end, 10);
  if (end == text || *end != '\0' || value <= 0 || value > kMaxCount) {
    return false;
  }
  *out = static_cast<int>(value);
  return true;
}

}  // namespace

int main(int argc, char* argv[]) {
  int captures = kDefaultCaptures;
  int launchesPerCapture = kDefaultLaunchesPerCapture;
  if ((argc > 1 && !parsePositive(argv[1], &captures)) ||
      (argc > 2 && !parsePositive(argv[2], &launchesPerCapture)) || argc > 3) {
    std::fprintf(stderr, "Usage: %s [captures] [launches_per_capture]\n", argv[0]);
    return static_cast<int>(TestOutcome::kFail);
  }

  int deviceCount = 0;
  hipError_t err = hipGetDeviceCount(&deviceCount);
  if (err == hipErrorNoDevice || (err == hipSuccess && deviceCount == 0)) {
    return reportBlocked("hipGetDeviceCount", err);
  }
  if (err != hipSuccess) {
    return reportFailure("hipGetDeviceCount failed -> %s (%d)", hipGetErrorName(err), err);
  }

  hipDeviceProp_t prop{};
  if ((err = hipGetDeviceProperties(&prop, 0)) != hipSuccess) {
    return reportFailure("hipGetDeviceProperties failed -> %s (%d)", hipGetErrorName(err), err);
  }

  StreamHandle origin;
  StreamHandle secondary;
  EventHandle forkEv;
  EventHandle joinEv;
  DeviceBuffer dInput;
  DeviceBuffer dTransformed;
  DeviceBuffer dSide;
  DeviceBuffer dOutput;
  if ((err = hipStreamCreateWithFlags(&origin.handle, hipStreamNonBlocking)) != hipSuccess ||
      (err = hipStreamCreateWithFlags(&secondary.handle, hipStreamNonBlocking)) != hipSuccess ||
      (err = hipEventCreateWithFlags(&forkEv.handle, hipEventDisableTiming)) != hipSuccess ||
      (err = hipEventCreateWithFlags(&joinEv.handle, hipEventDisableTiming)) != hipSuccess ||
      (err = hipMalloc(&dInput.ptr, kBufferBytes)) != hipSuccess ||
      (err = hipMalloc(&dTransformed.ptr, kBufferBytes)) != hipSuccess ||
      (err = hipMalloc(&dSide.ptr, kBufferBytes)) != hipSuccess ||
      (err = hipMalloc(&dOutput.ptr, kBufferBytes)) != hipSuccess) {
    return reportFailure("Stream/event/buffer setup failed -> %s (%d)", hipGetErrorName(err), err);
  }
  const PipelineBuffers buffers{dInput.ptr, dTransformed.ptr, dSide.ptr, dOutput.ptr};

  const int totalLaunches = captures * launchesPerCapture;
  std::printf("[ForkJoinPipeline] Device: %s (%s)\n", prop.name, prop.gcnArchName);
  std::printf("[ForkJoinPipeline] %d elements, %d transform rounds; %d captures, each instantiated "
              "once and launched %d times (%d verified launches)\n",
              kNumElements, kTransformRounds, captures, launchesPerCapture, totalLaunches);
  std::printf("[ForkJoinPipeline] Hang watchdog %lld ms on each capture/instantiate and each "
              "replay\n",
              static_cast<long long>(kHangTimeout.count()));
  std::printf("[ForkJoinPipeline] Each capture: origin -> fork event -> secondary stream waits and "
              "transforms -> join event -> origin combines\n\n");

  std::vector<uint32_t> expected(kNumElements);
  std::vector<uint32_t> hostOutput(kNumElements);
  double minReplayMs = 0.0;
  double maxReplayMs = 0.0;
  double totalReplayMs = 0.0;
  int verifiedLaunches = 0;

  for (int cap = 0; cap < captures; ++cap) {
    const uint32_t seed = captureSeed(cap);
    for (int i = 0; i < kNumElements; ++i) {
      expected[i] = referenceValue(static_cast<uint32_t>(i), seed);
    }

    const hipStream_t originStream = origin.handle;
    const hipStream_t secondaryStream = secondary.handle;
    const hipEvent_t fork = forkEv.handle;
    const hipEvent_t join = joinEv.handle;
    std::future<CaptureBuild> pending = std::async(std::launch::async, [=]() {
      return buildGraph(originStream, secondaryStream, fork, join, buffers, seed);
    });
    if (pending.wait_for(kHangTimeout) == std::future_status::timeout) {
      std::printf("[Watchdog] Capture %d did not finish capture/instantiate within %lld ms\n",
                  cap + 1, static_cast<long long>(kHangTimeout.count()));
      reportFailure("Capture %d: capture or graph instantiate hung (no completion within %lld ms)",
                    cap + 1, static_cast<long long>(kHangTimeout.count()));
      std::fflush(stdout);
      // Skip RAII teardown: destroying streams with a hung capture can block forever.
      std::_Exit(static_cast<int>(TestOutcome::kFail));
    }
    CaptureBuild build = pending.get();

    GraphHandle graph;
    graph.handle = build.graph;
    GraphExecHandle graphExec;
    graphExec.handle = build.exec;

    if (build.capErr.err != hipSuccess || graph.handle == nullptr) {
      return reportFailure("Capture %d: capture failed at %s -> %s (%d)", cap + 1,
                           build.capErr.step != nullptr ? build.capErr.step : "hipStreamEndCapture",
                           hipGetErrorName(build.capErr.err), build.capErr.err);
    }
    if (build.secondaryStatus != hipStreamCaptureStatusActive) {
      return reportFailure("Capture %d: secondary stream did not join the capture after waiting "
                           "on the fork event (status=%s)",
                           cap + 1, captureStatusToString(build.secondaryStatus));
    }
    if (build.shape.kernelNodes != kExpectedKernelNodes || !build.shape.transformAfterProduce ||
        !build.shape.sideAfterProduce || !build.shape.combineAfterTransform ||
        !build.shape.combineAfterSide) {
      return reportFailure("Capture %d: captured graph is missing fork/join dependencies "
                           "(kernel nodes=%zu, transform after produce=%s, side after produce=%s, "
                           "combine after transform=%s, combine after side=%s)",
                           cap + 1, build.shape.kernelNodes,
                           build.shape.transformAfterProduce ? "yes" : "no",
                           build.shape.sideAfterProduce ? "yes" : "no",
                           build.shape.combineAfterTransform ? "yes" : "no",
                           build.shape.combineAfterSide ? "yes" : "no");
    }
    if (build.instErr != hipSuccess) {
      return reportFailure("Capture %d: graph instantiate failed -> %s (%d)", cap + 1,
                           hipGetErrorName(build.instErr), build.instErr);
    }
    if (cap == 0) {
      std::printf("[GraphCapture] Secondary stream capture status after fork wait: %s\n",
                  captureStatusToString(build.secondaryStatus));
      std::printf("[GraphCapture] Graph: %zu kernel nodes; transform after produce: %s, side after "
                  "produce: %s; combine depends on transform: %s, on side: %s\n",
                  build.shape.kernelNodes, build.shape.transformAfterProduce ? "yes" : "no",
                  build.shape.sideAfterProduce ? "yes" : "no",
                  build.shape.combineAfterTransform ? "yes" : "no",
                  build.shape.combineAfterSide ? "yes" : "no");
    }

    for (int launch = 0; launch < launchesPerCapture; ++launch) {
      if ((err = hipMemsetAsync(buffers.input, 0, kBufferBytes, origin.handle)) != hipSuccess ||
          (err = hipMemsetAsync(buffers.transformed, 0, kBufferBytes, origin.handle)) != hipSuccess ||
          (err = hipMemsetAsync(buffers.side, 0, kBufferBytes, origin.handle)) != hipSuccess ||
          (err = hipMemsetAsync(buffers.output, 0, kBufferBytes, origin.handle)) != hipSuccess ||
          (err = hipGraphLaunch(graphExec.handle, origin.handle)) != hipSuccess) {
        return reportFailure("Capture %d launch %d: memset/graph launch failed -> %s (%d)",
                             cap + 1, launch + 1, hipGetErrorName(err), err);
      }

      double replayMs = 0.0;
      hipError_t waitErr = hipSuccess;
      const WaitStatus waitStatus = waitWithWatchdog(origin.handle, &replayMs, &waitErr);
      if (waitStatus == WaitStatus::kHung) {
        std::printf("[Watchdog] Capture %d launch %d still running after %.1f ms\n", cap + 1,
                    launch + 1, replayMs);
        reportFailure("Capture %d launch %d: graph replay hung (no completion within %lld ms)",
                      cap + 1, launch + 1, static_cast<long long>(kHangTimeout.count()));
        std::fflush(stdout);
        // Skip RAII teardown: destroying streams with hung work can block forever.
        std::_Exit(static_cast<int>(TestOutcome::kFail));
      }
      if (waitStatus == WaitStatus::kError) {
        return reportFailure("Capture %d launch %d: graph replay failed -> %s (%d)", cap + 1,
                             launch + 1, hipGetErrorName(waitErr), waitErr);
      }

      if ((err = hipMemcpy(hostOutput.data(), buffers.output, kBufferBytes,
                           hipMemcpyDeviceToHost)) != hipSuccess) {
        return reportFailure("Capture %d launch %d: output copy failed -> %s (%d)", cap + 1,
                             launch + 1, hipGetErrorName(err), err);
      }
      const int mismatch = findMismatch(hostOutput, expected);
      if (mismatch >= 0) {
        return reportFailure("Capture %d launch %d: output mismatch at element %d (got 0x%08x, "
                             "expected 0x%08x)",
                             cap + 1, launch + 1, mismatch, hostOutput[mismatch],
                             expected[mismatch]);
      }

      minReplayMs = (verifiedLaunches == 0) ? replayMs : std::min(minReplayMs, replayMs);
      maxReplayMs = std::max(maxReplayMs, replayMs);
      totalReplayMs += replayMs;
      ++verifiedLaunches;
    }

    if ((cap + 1) % kReportEvery == 0) {
      std::printf("[ForkJoinPipeline] Capture %d/%d: instantiated graph launched %d times, all "
                  "verified against host reference\n",
                  cap + 1, captures, launchesPerCapture);
    }
  }

  std::printf("\n[Summary] %d captures, %d launches of their instantiated graphs; all verified "
              "against host reference; replay min/avg/max = %.3f/%.3f/%.3f ms\n",
              captures, verifiedLaunches, minReplayMs,
              totalReplayMs / std::max(1, verifiedLaunches), maxReplayMs);
  std::printf("\nRESULT: PASS\n");
  return static_cast<int>(TestOutcome::kPass);
}

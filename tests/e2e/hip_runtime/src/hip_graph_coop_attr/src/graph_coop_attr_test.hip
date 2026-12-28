// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include <hip/hip_cooperative_groups.h>
#include <hip/hip_runtime.h>

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cerrno>
#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

namespace cg = cooperative_groups;

namespace {

constexpr int kBlocks = 4;
constexpr int kThreads = 64;
constexpr size_t kBufferBytes = kBlocks * sizeof(int);
constexpr unsigned kPhaseTimeoutSeconds = 30;

constexpr int kExitPass = 0;
constexpr int kExitFail = 1;
constexpr int kExitError = 2;
constexpr int kExitSkip = 77;

constexpr char kDefaultRocmPath[] = "/opt/rocm";
constexpr char kDetailPrefix[] = "DETAIL: ";
constexpr char kDevicePrefix[] = "DEVICE: ";
constexpr char kRuntimePrefix[] = "RUNTIME: ";
constexpr char kSelfExePath[] = "/proc/self/exe";

constexpr int kLabelWidth = 39;
constexpr int kStatusWidth = 8;

}  // namespace

#define HIP_CHECK(expr)                                                      \
  do {                                                                       \
    const hipError_t hipStatus = (expr);                                     \
    if (hipStatus != hipSuccess) {                                           \
      std::fprintf(stderr, "%s:%d: %s failed: %s\n", __FILE__, __LINE__,     \
                   #expr, hipGetErrorString(hipStatus));                     \
      return kExitError;                                                     \
    }                                                                        \
  } while (0)

/// Publishes one value per block, synchronizes the whole grid, then reads the
/// neighbouring block's value. The result is only correct when the launch is
/// cooperative, so a non-cooperative launch cannot silently pass.
__global__ void gridSyncKernel(int* slots, int* out) {
  cg::grid_group grid = cg::this_grid();
  if (threadIdx.x == 0) {
    slots[blockIdx.x] = blockIdx.x + 1;
  }
  grid.sync();
  if (threadIdx.x == 0) {
    out[blockIdx.x] = slots[(blockIdx.x + 1) % gridDim.x];
  }
}

namespace {

class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  ~DeviceBuffer() {
    if (ptr_ != nullptr) {
      static_cast<void>(hipFree(ptr_));
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  hipError_t allocate(size_t bytes) { return hipMalloc(&ptr_, bytes); }
  int* get() const { return static_cast<int*>(ptr_); }

 private:
  void* ptr_ = nullptr;
};

class StreamHandle {
 public:
  StreamHandle() = default;
  ~StreamHandle() {
    if (stream_ != nullptr) {
      static_cast<void>(hipStreamDestroy(stream_));
    }
  }

  StreamHandle(const StreamHandle&) = delete;
  StreamHandle& operator=(const StreamHandle&) = delete;

  hipError_t create() { return hipStreamCreate(&stream_); }
  hipStream_t get() const { return stream_; }

 private:
  hipStream_t stream_ = nullptr;
};

class GraphHandles {
 public:
  GraphHandles() = default;
  ~GraphHandles() {
    if (exec_ != nullptr) {
      static_cast<void>(hipGraphExecDestroy(exec_));
    }
    if (graph_ != nullptr) {
      static_cast<void>(hipGraphDestroy(graph_));
    }
  }

  GraphHandles(const GraphHandles&) = delete;
  GraphHandles& operator=(const GraphHandles&) = delete;

  hipGraph_t* graphAddress() { return &graph_; }
  hipGraphExec_t* execAddress() { return &exec_; }
  hipGraph_t graph() const { return graph_; }
  hipGraphExec_t exec() const { return exec_; }

 private:
  hipGraph_t graph_ = nullptr;
  hipGraphExec_t exec_ = nullptr;
};

std::string rocmPath() {
  const char* fromEnv = std::getenv("ROCM_PATH");
  return (fromEnv != nullptr && fromEnv[0] != '\0') ? fromEnv : kDefaultRocmPath;
}

std::vector<int> expectedValues() {
  std::vector<int> expected(kBlocks);
  for (int block = 0; block < kBlocks; ++block) {
    expected[block] = ((block + 1) % kBlocks) + 1;
  }
  return expected;
}

std::string formatValues(const std::vector<int>& values) {
  std::string text = "[";
  for (size_t i = 0; i < values.size(); ++i) {
    text += (i == 0 ? "" : " ") + std::to_string(values[i]);
  }
  return text + "]";
}

std::string loadedRuntimePath() {
  Dl_info info = {};
  if (dladdr(reinterpret_cast<void*>(&hipRuntimeGetVersion), &info) == 0 ||
      info.dli_fname == nullptr) {
    return "unknown";
  }
  return info.dli_fname;
}

int runInfoPhase() {
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  hipDeviceProp_t props = {};
  HIP_CHECK(hipGetDeviceProperties(&props, device));
  int coopSupported = 0;
  HIP_CHECK(hipDeviceGetAttribute(&coopSupported,
                                  hipDeviceAttributeCooperativeLaunch, device));
  std::printf("%s%s (%s)\n", kDevicePrefix, props.name, props.gcnArchName);
  std::printf("%s%s\n", kRuntimePrefix, loadedRuntimePath().c_str());
  return coopSupported != 0 ? kExitPass : kExitSkip;
}

int launchViaGraph(void** args, hipStream_t stream) {
  hipKernelNodeParams params = {};
  params.func = reinterpret_cast<void*>(gridSyncKernel);
  params.gridDim = dim3(kBlocks);
  params.blockDim = dim3(kThreads);
  params.sharedMemBytes = 0;
  params.kernelParams = args;
  params.extra = nullptr;

  GraphHandles handles;
  hipGraphNode_t node = nullptr;
  HIP_CHECK(hipGraphCreate(handles.graphAddress(), 0));
  HIP_CHECK(
      hipGraphAddKernelNode(&node, handles.graph(), nullptr, 0, &params));

  hipKernelNodeAttrValue attr = {};
  attr.cooperative = 1;
  HIP_CHECK(hipGraphKernelNodeSetAttribute(
      node, hipKernelNodeAttributeCooperative, &attr));

  hipKernelNodeAttrValue readBack = {};
  HIP_CHECK(hipGraphKernelNodeGetAttribute(
      node, hipKernelNodeAttributeCooperative, &readBack));
  if (readBack.cooperative != 1) {
    std::printf("%sattribute read back as %d, expected 1\n", kDetailPrefix,
                readBack.cooperative);
    return kExitFail;
  }

  HIP_CHECK(hipGraphInstantiate(handles.execAddress(), handles.graph(), nullptr,
                                nullptr, 0));

  // Launch/sync failures indicate the cooperative attribute was ignored
  // (non-cooperative grid.sync() fault), not a harness/API setup problem.
  {
    const hipError_t status = hipGraphLaunch(handles.exec(), stream);
    if (status != hipSuccess) {
      std::fprintf(stderr, "%s:%d: hipGraphLaunch failed: %s\n", __FILE__,
                   __LINE__, hipGetErrorString(status));
      return kExitFail;
    }
  }
  {
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      std::fprintf(stderr, "%s:%d: hipStreamSynchronize failed: %s\n", __FILE__,
                   __LINE__, hipGetErrorString(status));
      return kExitFail;
    }
  }
  return kExitPass;
}

int launchDirectly(void** args, hipStream_t stream) {
  HIP_CHECK(hipLaunchCooperativeKernel(reinterpret_cast<void*>(gridSyncKernel),
                                       dim3(kBlocks), dim3(kThreads), args, 0,
                                       stream));
  HIP_CHECK(hipStreamSynchronize(stream));
  return kExitPass;
}

int runLaunchPhase(bool useGraph) {
  DeviceBuffer slots;
  DeviceBuffer out;
  StreamHandle stream;
  HIP_CHECK(slots.allocate(kBufferBytes));
  HIP_CHECK(out.allocate(kBufferBytes));
  HIP_CHECK(stream.create());
  HIP_CHECK(hipMemset(slots.get(), 0, kBufferBytes));
  HIP_CHECK(hipMemset(out.get(), 0, kBufferBytes));

  int* slotsPtr = slots.get();
  int* outPtr = out.get();
  void* args[] = {&slotsPtr, &outPtr};

  const int launchStatus = useGraph ? launchViaGraph(args, stream.get())
                                    : launchDirectly(args, stream.get());
  if (launchStatus != kExitPass) {
    return launchStatus;
  }

  std::vector<int> host(kBlocks);
  HIP_CHECK(hipMemcpy(host.data(), out.get(), kBufferBytes,
                      hipMemcpyDeviceToHost));

  const std::vector<int> expected = expectedValues();
  const bool ok = host == expected;
  if (ok) {
    std::printf("%sout = %s\n", kDetailPrefix, formatValues(host).c_str());
  } else {
    std::printf("%sout = %s, expected %s\n", kDetailPrefix,
                formatValues(host).c_str(), formatValues(expected).c_str());
  }
  return ok ? kExitPass : kExitFail;
}

struct PhaseOutcome {
  int exitCode = -1;
  int signalNumber = 0;
  std::string detail;
  std::string output;
};

bool isReportedLine(const std::string& line) {
  return line.rfind(kDetailPrefix, 0) == 0 ||
         line.rfind(kDevicePrefix, 0) == 0 ||
         line.rfind(kRuntimePrefix, 0) == 0;
}

std::string readAll(int fd) {
  std::string data;
  char buffer[4096];
  while (true) {
    const ssize_t count = read(fd, buffer, sizeof(buffer));
    if (count < 0 && errno == EINTR) {
      continue;
    }
    if (count <= 0) {
      break;
    }
    data.append(buffer, static_cast<size_t>(count));
  }
  return data;
}

std::string extractField(const std::string& output, const char* prefix) {
  const size_t prefixLength = std::strlen(prefix);
  std::string value;
  size_t position = 0;
  while (position < output.size()) {
    size_t end = output.find('\n', position);
    if (end == std::string::npos) {
      end = output.size();
    }
    const std::string line = output.substr(position, end - position);
    if (line.rfind(prefix, 0) == 0) {
      value = line.substr(prefixLength);
    }
    position = end + 1;
  }
  return value;
}

std::string diagnosticOutput(const std::string& output) {
  std::string filtered;
  size_t position = 0;
  while (position < output.size()) {
    size_t end = output.find('\n', position);
    if (end == std::string::npos) {
      end = output.size();
    }
    const std::string line = output.substr(position, end - position);
    if (!line.empty() && !isReportedLine(line)) {
      filtered += line + "\n";
    }
    position = end + 1;
  }
  return filtered;
}

PhaseOutcome runPhaseProcess(const char* phase) {
  PhaseOutcome outcome;
  int fds[2] = {-1, -1};
  if (pipe(fds) != 0) {
    outcome.output = "pipe() failed\n";
    return outcome;
  }

  const pid_t pid = fork();
  if (pid < 0) {
    close(fds[0]);
    close(fds[1]);
    outcome.output = "fork() failed\n";
    return outcome;
  }

  if (pid == 0) {
    close(fds[0]);
    dup2(fds[1], STDOUT_FILENO);
    dup2(fds[1], STDERR_FILENO);
    close(fds[1]);
    execl(kSelfExePath, kSelfExePath, phase, static_cast<char*>(nullptr));
    _exit(kExitError);
  }

  close(fds[1]);
  outcome.output = readAll(fds[0]);
  close(fds[0]);

  int status = 0;
  while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
  }
  if (WIFEXITED(status)) {
    outcome.exitCode = WEXITSTATUS(status);
  } else if (WIFSIGNALED(status)) {
    outcome.signalNumber = WTERMSIG(status);
  }
  outcome.detail = extractField(outcome.output, kDetailPrefix);
  return outcome;
}

bool phasePassed(const PhaseOutcome& outcome) {
  return outcome.signalNumber == 0 && outcome.exitCode == kExitPass;
}

const char* statusLabel(const PhaseOutcome& outcome) {
  if (outcome.signalNumber == SIGALRM) {
    return "TIMEOUT";
  }
  if (outcome.signalNumber != 0) {
    return "CRASH";
  }
  switch (outcome.exitCode) {
    case kExitPass:
      return "PASS";
    case kExitFail:
      return "FAIL";
    case kExitSkip:
      return "SKIP";
    default:
      return "ERROR";
  }
}

std::string detailText(const PhaseOutcome& outcome) {
  if (!outcome.detail.empty()) {
    return outcome.detail;
  }
  if (outcome.signalNumber == SIGALRM) {
    return "no result within " + std::to_string(kPhaseTimeoutSeconds) + "s";
  }
  if (outcome.signalNumber != 0) {
    return "killed by signal " + std::to_string(outcome.signalNumber) + " (" +
           strsignal(outcome.signalNumber) + ")";
  }
  return "exit code " + std::to_string(outcome.exitCode);
}

void printSeparator() {
  std::printf("  %s %s %s\n", std::string(kLabelWidth, '-').c_str(),
              std::string(kStatusWidth, '-').c_str(),
              std::string(30, '-').c_str());
}

void printRow(const char* label, const char* status, const std::string& detail) {
  std::printf("  %-*s %-*s %s\n", kLabelWidth, label, kStatusWidth, status,
              detail.c_str());
}

void printDiagnostics(const char* phase, const PhaseOutcome& outcome) {
  const std::string text = diagnosticOutput(outcome.output);
  if (text.empty()) {
    return;
  }
  std::printf("\n  output of phase '%s':\n", phase);
  size_t position = 0;
  while (position < text.size()) {
    size_t end = text.find('\n', position);
    if (end == std::string::npos) {
      end = text.size();
    }
    std::printf("    | %s\n", text.substr(position, end - position).c_str());
    position = end + 1;
  }
}

std::string fieldOrUnknown(const std::string& output, const char* prefix) {
  const std::string value = extractField(output, prefix);
  return value.empty() ? "unknown" : value;
}

int runAllPhases() {
  const PhaseOutcome info = runPhaseProcess("info");

  std::printf("HIP graph cooperative kernel-node attribute test\n");
  std::printf("  ROCM_PATH   : %s\n", rocmPath().c_str());
  std::printf("  HIP runtime : %s\n",
              fieldOrUnknown(info.output, kRuntimePrefix).c_str());
  std::printf("  Device      : %s\n\n",
              fieldOrUnknown(info.output, kDevicePrefix).c_str());

  if (info.exitCode == kExitSkip) {
    std::printf("  VERDICT: SKIP - device does not support cooperative launch\n");
    return kExitSkip;
  }
  if (!phasePassed(info)) {
    printDiagnostics("info", info);
    std::printf("\n  VERDICT: ERROR - device query failed\n");
    return kExitError;
  }

  printRow("PHASE", "STATUS", "DETAIL");
  printSeparator();
  const PhaseOutcome direct = runPhaseProcess("direct");
  printRow("direct cooperative launch", statusLabel(direct), detailText(direct));
  const PhaseOutcome graph = runPhaseProcess("graph");
  printRow("graph node with cooperative attribute", statusLabel(graph),
           detailText(graph));

  if (!phasePassed(direct)) {
    printDiagnostics("direct", direct);
    std::printf(
        "\n  VERDICT: ERROR - the control launch failed, the graph result is "
        "not meaningful\n");
    return kExitError;
  }
  // A HIP API failure says nothing about the defect, so keep it out of FAIL.
  if (graph.signalNumber == 0 && graph.exitCode == kExitError) {
    printDiagnostics("graph", graph);
    std::printf("\n  VERDICT: ERROR - the graph phase hit a HIP API failure\n");
    return kExitError;
  }
  if (!phasePassed(graph)) {
    printDiagnostics("graph", graph);
    std::printf(
        "\n  VERDICT: FAIL - hipKernelNodeAttributeCooperative is accepted by "
        "the node but ignored at launch\n");
    return kExitFail;
  }

  std::printf("\n  VERDICT: PASS - the graph node honours the cooperative "
              "attribute\n");
  return kExitPass;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 1) {
    alarm(kPhaseTimeoutSeconds);
    const std::string phase = argv[1];
    if (phase == "info") {
      return runInfoPhase();
    }
    if (phase == "direct") {
      return runLaunchPhase(false);
    }
    if (phase == "graph") {
      return runLaunchPhase(true);
    }
    std::fprintf(stderr, "unknown phase '%s', expected info|direct|graph\n",
                 phase.c_str());
    return kExitError;
  }
  return runAllPhases();
}

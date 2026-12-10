// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Shared workload helpers for the HIP graph low-ROI collapse tests.
//
// Exit codes: 0 pass, 1 fail, 2 machine cannot host the run, 3 bad usage.

#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace hgl {

enum ExitCode { kPass = 0, kFail = 1, kSkip = 2, kUsage = 3 };

#define HGL_CHECK(expr)                                                              \
  do {                                                                               \
    hipError_t _e = (expr);                                                          \
    if (_e != hipSuccess) {                                                          \
      std::fprintf(stderr, "[FAIL] %s:%d %s -> %s\n", __FILE__, __LINE__, #expr,     \
                   hipGetErrorString(_e));                                           \
      std::exit(hgl::kFail);                                                         \
    }                                                                                \
  } while (0)

// Spins on the GPU clock. An arithmetic loop whose result never reaches memory is
// deleted by the compiler, which silently removes the delay.
__device__ static inline void spinTicks(uint64_t ticks) {
  if (!ticks) return;
  uint64_t t0 = wall_clock64();
  while (static_cast<uint64_t>(wall_clock64()) - t0 < ticks) {
  }
}

__global__ static void delayKernel(uint64_t ticks) { spinTicks(ticks); }

// Only collapse_correctness.cpp uses these three; the attribute keeps the other
// workloads from warning about them.
//
// Read first, spin, write last. These kernels touch 1024 ints and finish in about a
// microsecond, less than it takes to dispatch the next node, so a consumer that
// wrongly ran without waiting would still read the finished value and the lost
// dependency would leave no trace. Reading early and writing late stretches the gap
// between the two to `ticks`, which is the window a wrong order has to be caught in.
// Spinning in the middle rather than up front matters: if a producer and its consumer
// both spin before touching memory they simply finish together, which measured worse
// than no delay at all. ticks=0 for the timed pass, which must not change.
[[maybe_unused]] __global__ static void setKernel(int* a, int v, int n, uint64_t ticks) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  spinTicks(ticks);
  if (i < n) a[i] = v;
}

[[maybe_unused]] __global__ static void mulKernel(const int* in, int* out, int k, int n,
                                                  uint64_t ticks) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int v = (i < n) ? in[i] : 0;
  spinTicks(ticks);
  if (i < n) out[i] = v * k;
}

[[maybe_unused]] __global__ static void addKernel(const int* a, const int* b, int* out,
                                                  int n, uint64_t ticks) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int va = (i < n) ? a[i] : 0;
  int vb = (i < n) ? b[i] : 0;
  spinTicks(ticks);
  if (i < n) out[i] = va + vb;
}

inline int currentDevice() {
  int dev = 0;
  HGL_CHECK(hipGetDevice(&dev));
  return dev;
}

inline std::string archName() {
  hipDeviceProp_t prop{};
  HGL_CHECK(hipGetDeviceProperties(&prop, currentDevice()));
  std::string arch(prop.gcnArchName);
  return arch.substr(0, arch.find(':'));
}

// The gate weighs a kernel as ceil(launch_threads / machineThreads()), floored at 1.
// machineThreads() is the compute-unit count times the maximum threads per CU.
inline size_t machineThreads() {
  hipDeviceProp_t prop{};
  HGL_CHECK(hipGetDeviceProperties(&prop, currentDevice()));
  return static_cast<size_t>(prop.multiProcessorCount) *
         static_cast<size_t>(prop.maxThreadsPerMultiProcessor);
}

inline uint64_t usToTicks(double us) {
  int khz = 0;
  HGL_CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, currentDevice()));
  if (khz <= 0) return 0;
  return static_cast<uint64_t>(static_cast<double>(khz) * 1000.0 * us / 1e6);
}

// ---------------------------------------------------------------------------
// Graph building
// ---------------------------------------------------------------------------

// Shape only. Duration is the separate `ticks` argument every builder takes, since
// the gate weighs a node by its thread count and not by how long it runs.
struct KernelSize {
  dim3 grid{1};
  dim3 block{64};
};

inline size_t threadsOf(const KernelSize& k) {
  return static_cast<size_t>(k.grid.x) * k.grid.y * k.grid.z * k.block.x * k.block.y *
         k.block.z;
}

inline hipGraphNode_t addDelay(hipGraph_t g, const std::vector<hipGraphNode_t>& deps,
                               const KernelSize& size, uint64_t ticks) {
  hipKernelNodeParams p{};
  p.func = reinterpret_cast<void*>(delayKernel);
  p.gridDim = size.grid;
  p.blockDim = size.block;
  p.sharedMemBytes = 0;
  void* args[] = {const_cast<uint64_t*>(&ticks)};
  p.kernelParams = args;
  p.extra = nullptr;
  hipGraphNode_t n{};
  HGL_CHECK(hipGraphAddKernelNode(&n, g, deps.empty() ? nullptr : deps.data(), deps.size(),
                                  &p));
  return n;
}

inline hipGraphNode_t addEmpty(hipGraph_t g, const std::vector<hipGraphNode_t>& deps) {
  hipGraphNode_t n{};
  HGL_CHECK(hipGraphAddEmptyNode(&n, g, deps.empty() ? nullptr : deps.data(), deps.size()));
  return n;
}

inline hipGraphNode_t addMemcpy1D(hipGraph_t g, const std::vector<hipGraphNode_t>& deps,
                                  void* dst, void* src, size_t bytes) {
  hipGraphNode_t n{};
  HGL_CHECK(hipGraphAddMemcpyNode1D(&n, g, deps.empty() ? nullptr : deps.data(),
                                    deps.size(), dst, src, bytes,
                                    hipMemcpyDeviceToDevice));
  return n;
}

// A serial chain. One execution path, so it produces a single segment and the gate
// declines it (segments < 2).
inline hipGraph_t buildChain(int nodes, uint64_t ticks, KernelSize size = {}) {
  hipGraph_t g{};
  HGL_CHECK(hipGraphCreate(&g, 0));
  std::vector<hipGraphNode_t> prev;
  for (int i = 0; i < nodes; ++i) {
    hipGraphNode_t n = addDelay(g, prev, size, ticks);
    prev = {n};
  }
  return g;
}

// A -> {B, C} -> D.
inline hipGraph_t buildDiamond(uint64_t ticks, KernelSize size = {}) {
  hipGraph_t g{};
  HGL_CHECK(hipGraphCreate(&g, 0));
  hipGraphNode_t a = addDelay(g, {}, size, ticks);
  hipGraphNode_t b = addDelay(g, {a}, size, ticks);
  hipGraphNode_t c = addDelay(g, {a}, size, ticks);
  addDelay(g, {b, c}, size, ticks);
  return g;
}

// One root, `width` independent branches, one join. The join has `width` predecessors,
// which is what drives cross-stream dependency count.
inline hipGraph_t buildFanOutFanIn(int width, uint64_t ticks, KernelSize size = {}) {
  hipGraph_t g{};
  HGL_CHECK(hipGraphCreate(&g, 0));
  hipGraphNode_t root = addDelay(g, {}, size, ticks);
  std::vector<hipGraphNode_t> branches;
  branches.reserve(width);
  for (int i = 0; i < width; ++i) branches.push_back(addDelay(g, {root}, size, ticks));
  addDelay(g, branches, size, ticks);
  return g;
}

// `levels` fully-connected stages of `width` nodes. Levels above 4 trip the runtime's
// max_dependency_level_ > 4 guard, which skips collapse regardless of the ROI gate.
inline hipGraph_t buildMultiLevel(int levels, int width, uint64_t ticks,
                                  KernelSize size = {}) {
  hipGraph_t g{};
  HGL_CHECK(hipGraphCreate(&g, 0));
  std::vector<hipGraphNode_t> prev;
  for (int l = 0; l < levels; ++l) {
    std::vector<hipGraphNode_t> cur;
    cur.reserve(width);
    for (int w = 0; w < width; ++w) cur.push_back(addDelay(g, prev, size, ticks));
    prev = cur;
  }
  return g;
}

// Graph shapes modelled on the PyFR couette workload.

inline hipGraph_t buildPyfrGraph3(uint64_t ticks, KernelSize size = {}) {
  hipGraph_t g{};
  HGL_CHECK(hipGraphCreate(&g, 0));
  hipGraphNode_t a0 = addDelay(g, {}, size, ticks);
  hipGraphNode_t a1 = addDelay(g, {a0}, size, ticks);
  hipGraphNode_t a2 = addDelay(g, {a1}, size, ticks);
  hipGraphNode_t b0 = addDelay(g, {}, size, ticks);
  hipGraphNode_t b1 = addDelay(g, {b0}, size, ticks);
  hipGraphNode_t b2 = addDelay(g, {b1}, size, ticks);

  std::vector<hipGraphNode_t> tails{a2, b2};
  std::vector<hipGraphNode_t> l1;
  l1.reserve(6);
  for (int i = 0; i < 6; ++i) l1.push_back(addDelay(g, tails, size, ticks));

  hipGraphNode_t e0 = addEmpty(g, {l1[0], l1[1], l1[2]});
  hipGraphNode_t e1 = addEmpty(g, {l1[3], l1[4], l1[5]});

  std::vector<hipGraphNode_t> empties{e0, e1};
  for (int i = 0; i < 3; ++i) addDelay(g, empties, size, ticks);
  return g;
}

inline hipGraph_t buildPyfrGraph5(uint64_t ticks, KernelSize size = {}) {
  hipGraph_t g{};
  HGL_CHECK(hipGraphCreate(&g, 0));
  hipGraphNode_t a = addDelay(g, {}, size, ticks);
  addDelay(g, {a}, size, ticks);
  hipGraphNode_t b = addDelay(g, {}, size, ticks);
  addDelay(g, {b}, size, ticks);
  return g;
}

inline hipGraph_t buildPyfrGraph7(uint64_t ticks, void* buf1, void* buf2,
                                  KernelSize size = {}) {
  hipGraph_t g{};
  HGL_CHECK(hipGraphCreate(&g, 0));
  hipGraphNode_t a0 = addDelay(g, {}, size, ticks);
  hipGraphNode_t a1 = addMemcpy1D(g, {a0}, buf1, buf2, 18432);
  hipGraphNode_t b0 = addDelay(g, {}, size, ticks);
  hipGraphNode_t b1 = addMemcpy1D(g, {b0}, buf2, buf1, 24576);
  std::vector<hipGraphNode_t> tails{a1, b1};
  for (int i = 0; i < 3; ++i) addDelay(g, tails, size, ticks);
  return g;
}

// ---------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------

struct LaunchStats {
  double steady_us{0};  // wall time per launch including drain; rep-count independent
  double avg_us{0};
  double p50_us{0};
  double p99_us{0};
  double min_us{0};
  double max_us{0};
  int samples{0};
};

inline double percentile(std::vector<double>& v, double q) {
  if (v.empty()) return 0.0;
  size_t i = static_cast<size_t>(q * (v.size() - 1));
  std::nth_element(v.begin(), v.begin() + i, v.end());
  return v[i];
}

// Times the hipGraphLaunch call itself: the host-side submission cost.
inline LaunchStats benchLaunch(hipGraphExec_t exec, hipStream_t stream, int warmup,
                               int reps) {
  for (int i = 0; i < warmup; ++i) {
    HGL_CHECK(hipGraphLaunch(exec, stream));
  }
  HGL_CHECK(hipStreamSynchronize(stream));

  // hipGraphLaunch is async, so per-call stats depend on reps: early calls measure
  // submission, later ones the GPU drain rate once the queue saturates. steady_us
  // does not depend on reps; it is the sustained cost of one launch.
  std::vector<double> us;
  us.reserve(reps);
  auto wall0 = std::chrono::steady_clock::now();
  for (int i = 0; i < reps; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    HGL_CHECK(hipGraphLaunch(exec, stream));
    auto t1 = std::chrono::steady_clock::now();
    us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  HGL_CHECK(hipStreamSynchronize(stream));
  auto wall1 = std::chrono::steady_clock::now();

  LaunchStats s;
  s.samples = reps;
  s.steady_us =
      reps ? std::chrono::duration<double, std::micro>(wall1 - wall0).count() / reps
           : 0.0;
  if (us.empty()) return s;
  double sum = 0;
  for (double v : us) sum += v;
  s.avg_us = sum / reps;
  s.min_us = *std::min_element(us.begin(), us.end());
  s.max_us = *std::max_element(us.begin(), us.end());
  s.p50_us = percentile(us, 0.50);
  s.p99_us = percentile(us, 0.99);
  return s;
}

// ---------------------------------------------------------------------------
// Result output: one JSON object per case on stdout, prefixed so the driver can
// pick it out of surrounding runtime chatter.
// ---------------------------------------------------------------------------

constexpr const char* kResultPrefix = "HGLRESULT ";

// Quotes, backslashes and control characters, which would otherwise end the string
// early and make the driver discard the whole line as unparsable. Case and topology
// names are fixed today, but --shape and runtime strings reach here too.
inline std::string jsonEscape(const std::string& v) {
  std::string out;
  for (char c : v) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[7];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out;
}

// HIP runtime this process loaded, e.g. "7.17.26412". hipRuntimeGetVersion packs it
// as HIP_VERSION does in hip_version.h.
inline std::string runtimeVersion() {
  int v = 0;
  if (hipRuntimeGetVersion(&v) != hipSuccess) return "unknown";
  return std::to_string(v / 10000000) + "." + std::to_string(v / 100000 % 100) + "." +
         std::to_string(v % 100000);
}

class Result {
 public:
  // Every line names the runtime that produced it, so a result is tied to the library
  // the workload loaded and not the one the driver expects it to.
  explicit Result(const std::string& name) {
    add("case", name);
    add("hip_runtime", runtimeVersion());
  }

  Result& add(const std::string& k, const std::string& v) {
    append("\"" + jsonEscape(k) + "\":\"" + jsonEscape(v) + "\"");
    return *this;
  }
  Result& add(const std::string& k, double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.4f", v);
    append("\"" + k + "\":" + buf);
    return *this;
  }
  Result& add(const std::string& k, long long v) {
    append("\"" + k + "\":" + std::to_string(v));
    return *this;
  }
  Result& add(const std::string& k, int v) { return add(k, static_cast<long long>(v)); }
  Result& add(const std::string& k, size_t v) {
    return add(k, static_cast<long long>(v));
  }
  Result& add(const std::string& k, bool v) {
    append("\"" + k + "\":" + (v ? "true" : "false"));
    return *this;
  }
  Result& add(const std::string& k, const LaunchStats& s) {
    add(k + "_steady_us", s.steady_us);
    add(k + "_avg_us", s.avg_us);
    add(k + "_p50_us", s.p50_us);
    add(k + "_p99_us", s.p99_us);
    add(k + "_min_us", s.min_us);
    add(k + "_max_us", s.max_us);
    return *this;
  }

  void emit() const { std::printf("%s{%s}\n", kResultPrefix, body_.c_str()); std::fflush(stdout); }

 private:
  void append(const std::string& kv) {
    if (!body_.empty()) body_ += ",";
    body_ += kv;
  }
  std::string body_;
};

// ---------------------------------------------------------------------------
// Preconditions
// ---------------------------------------------------------------------------

// Exit 2 rather than 1 when the machine simply cannot host the run, so the driver
// reports a skip. A missing GPU is not a defect in the runtime under test.
inline void requireGpu() {
  int count = 0;
  hipError_t e = hipGetDeviceCount(&count);
  if (e != hipSuccess || count == 0) {
    std::fprintf(stderr, "[SKIP] no usable GPU (%s)\n",
                 e == hipSuccess ? "device count 0" : hipGetErrorString(e));
    std::exit(kSkip);
  }
}

inline uint64_t requireTicks(double micros) {
  uint64_t ticks = usToTicks(micros);
  if (ticks == 0) {
    std::fprintf(stderr, "[SKIP] hipDeviceAttributeWallClockRate reported 0; cannot "
                         "size a %.1f us kernel\n",
                 micros);
    std::exit(kSkip);
  }
  return ticks;
}

inline int intArg(const char* name, const char* value, int lo, int hi) {
  char* end = nullptr;
  long v = std::strtol(value, &end, 10);
  if (end == value || *end != '\0' || v < lo || v > hi) {
    std::fprintf(stderr, "[FAIL] %s: '%s' is not an integer in [%d, %d]\n", name, value,
                 lo, hi);
    std::exit(kUsage);
  }
  return static_cast<int>(v);
}

}  // namespace hgl

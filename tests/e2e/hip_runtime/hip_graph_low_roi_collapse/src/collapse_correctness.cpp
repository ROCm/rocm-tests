// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
// Adapted from hip-tests hipGraphCollapseCorrectness.cc and hipGraphPyFRCouette.cc (ROCm/rocm-systems, MIT).

// Collapse correctness and throughput, on both gate paths.
//
// DEBUG_HIP_GRAPH_MIN_OVERLAP is read once at hipGraphInstantiate, so the caller
// selects the path; this binary does not set it.

#include "collapse_common.hpp"

#include <vector>

namespace {

constexpr int kElems = 1024;
constexpr int kBlock = 256;
constexpr int kGrid = (kElems + kBlock - 1) / kBlock;
// 0xFF bytes read back as this. Any surviving poison means a consumer ran before its
// producer, which is the failure a dropped dependency produces.
constexpr int kPoison = static_cast<int>(0xFFFFFFFF);
// Delay per write in the correctness-only passes. Long enough to outlast a node
// dispatch (~1.4 us), so a consumer that started early is still reading poison.
constexpr double kVerifyUs = 20.0;

struct Buffers {
  int* a{};
  int* b{};
  int* c{};
  int* out{};
  size_t bytes{};
};

Buffers allocBuffers() {
  Buffers f;
  f.bytes = static_cast<size_t>(kElems) * sizeof(int);
  HGL_CHECK(hipMalloc(&f.a, f.bytes));
  HGL_CHECK(hipMalloc(&f.b, f.bytes));
  HGL_CHECK(hipMalloc(&f.c, f.bytes));
  HGL_CHECK(hipMalloc(&f.out, f.bytes));
  return f;
}

void freeBuffers(Buffers& f) {
  HGL_CHECK(hipFree(f.a));
  HGL_CHECK(hipFree(f.b));
  HGL_CHECK(hipFree(f.c));
  HGL_CHECK(hipFree(f.out));
}

hipGraphNode_t addKernelNode(hipGraph_t g, const std::vector<hipGraphNode_t>& deps,
                             void* func, std::vector<void*> args) {
  hipKernelNodeParams p{};
  p.func = func;
  p.gridDim = dim3(kGrid);
  p.blockDim = dim3(kBlock);
  p.sharedMemBytes = 0;
  p.kernelParams = args.data();
  p.extra = nullptr;
  hipGraphNode_t n{};
  HGL_CHECK(hipGraphAddKernelNode(&n, g, deps.empty() ? nullptr : deps.data(),
                                  deps.size(), &p));
  return n;
}

void poison(const Buffers& f, hipStream_t s) {
  HGL_CHECK(hipMemsetAsync(f.a, 0xFF, f.bytes, s));
  HGL_CHECK(hipMemsetAsync(f.b, 0xFF, f.bytes, s));
  HGL_CHECK(hipMemsetAsync(f.c, 0xFF, f.bytes, s));
  HGL_CHECK(hipMemsetAsync(f.out, 0xFF, f.bytes, s));
}

// Returns the index of the first wrong element, or -1.
int firstMismatch(const std::vector<int>& host, int expected) {
  for (int i = 0; i < kElems; ++i) {
    if (host[i] != expected) return i;
  }
  return -1;
}

// A -> {B = A*2, C = A*3} -> D = B + C. With A = 1, D must be 5.
// A dropped or reordered dependency leaves poison, or a stale value, in out.
//
// ticks delays every write, widening the window in which a consumer that started too
// early reads poison. 0 for the timed pass, since it would otherwise swamp the launch
// time the speedup ratio is taken from.
int runDiamond(int iterations, uint64_t ticks, double* out_avg_launch_us) {
  Buffers f = allocBuffers();

  int one = 1, two = 2, three = 3, n = kElems;
  void *ap = f.a, *bp = f.b, *cp = f.c, *op = f.out;

  hipGraph_t g{};
  HGL_CHECK(hipGraphCreate(&g, 0));
  hipGraphNode_t set = addKernelNode(g, {}, reinterpret_cast<void*>(hgl::setKernel),
                                     {&ap, &one, &n, &ticks});
  hipGraphNode_t nb = addKernelNode(g, {set}, reinterpret_cast<void*>(hgl::mulKernel),
                                    {&ap, &bp, &two, &n, &ticks});
  hipGraphNode_t nc = addKernelNode(g, {set}, reinterpret_cast<void*>(hgl::mulKernel),
                                    {&ap, &cp, &three, &n, &ticks});
  addKernelNode(g, {nb, nc}, reinterpret_cast<void*>(hgl::addKernel),
                {&bp, &cp, &op, &n, &ticks});

  hipGraphExec_t exec{};
  HGL_CHECK(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0));

  hipStream_t s{};
  HGL_CHECK(hipStreamCreate(&s));

  std::vector<int> host(kElems);
  int failures = 0;
  double launch_us_total = 0;

  for (int it = 0; it < iterations; ++it) {
    poison(f, s);
    auto t0 = std::chrono::steady_clock::now();
    HGL_CHECK(hipGraphLaunch(exec, s));
    auto t1 = std::chrono::steady_clock::now();
    launch_us_total += std::chrono::duration<double, std::micro>(t1 - t0).count();

    HGL_CHECK(hipMemcpyAsync(host.data(), f.out, f.bytes, hipMemcpyDeviceToHost, s));
    HGL_CHECK(hipStreamSynchronize(s));

    int bad = firstMismatch(host, 5);
    if (bad >= 0) {
      ++failures;
      if (failures <= 3) {
        std::fprintf(stderr,
                     "[FAIL] diamond iteration %d element %d: expected 5, got %d%s\n",
                     it, bad, host[bad],
                     host[bad] == kPoison ? " (poison, consumer ran before producer)"
                                          : "");
      }
    }
  }

  *out_avg_launch_us = iterations ? launch_us_total / iterations : 0.0;

  HGL_CHECK(hipStreamDestroy(s));
  HGL_CHECK(hipGraphExecDestroy(exec));
  HGL_CHECK(hipGraphDestroy(g));
  freeBuffers(f);
  return failures;
}

// Boundary behaviour when nodes are disabled. Collapse changes how segment-boundary
// synchronisation is done, so disabling a node at a boundary must still produce the
// value the remaining graph implies.
//
// Graph: set(a=1); b = a*2; c_first = a*3; c_last = a*4 (overwrites c); out = b + c.
// All enabled:       b=2, c=4        -> 6
// c_first disabled:  b=2, c=4        -> 6   (c_last still writes c)
// c_last disabled:   b=2, c=3        -> 5
// both disabled:     b=2, c=memset   -> 1   (0xFF bytes read back as -1)
struct BoundaryCase {
  const char* name;
  bool disable_first;
  bool disable_last;
  int expected;
};

int runBoundary(int iterations, uint64_t ticks) {
  const BoundaryCase cases[] = {
      {"all_enabled", false, false, 6},
      {"disable_first_consumer", true, false, 6},
      {"disable_last_producer", false, true, 5},
      {"disable_producer_segment", true, true, 2 + kPoison},
  };

  int failures = 0;
  for (const BoundaryCase& bc : cases) {
    Buffers f = allocBuffers();
    int one = 1, two = 2, three = 3, four = 4, n = kElems;
    void *ap = f.a, *bp = f.b, *cp = f.c, *op = f.out;

    hipGraph_t g{};
    HGL_CHECK(hipGraphCreate(&g, 0));
    hipGraphNode_t set = addKernelNode(g, {}, reinterpret_cast<void*>(hgl::setKernel),
                                       {&ap, &one, &n, &ticks});
    hipGraphNode_t nb = addKernelNode(g, {set}, reinterpret_cast<void*>(hgl::mulKernel),
                                      {&ap, &bp, &two, &n, &ticks});
    hipGraphNode_t c_first =
        addKernelNode(g, {set}, reinterpret_cast<void*>(hgl::mulKernel),
                      {&ap, &cp, &three, &n, &ticks});
    hipGraphNode_t c_last =
        addKernelNode(g, {c_first}, reinterpret_cast<void*>(hgl::mulKernel),
                      {&ap, &cp, &four, &n, &ticks});
    addKernelNode(g, {nb, c_last}, reinterpret_cast<void*>(hgl::addKernel),
                  {&bp, &cp, &op, &n, &ticks});

    hipGraphExec_t exec{};
    HGL_CHECK(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0));

    // hipGraphNodeSetEnabled applies to the instantiated exec, not the graph.
    if (bc.disable_first) HGL_CHECK(hipGraphNodeSetEnabled(exec, c_first, 0));
    if (bc.disable_last) HGL_CHECK(hipGraphNodeSetEnabled(exec, c_last, 0));

    hipStream_t s{};
    HGL_CHECK(hipStreamCreate(&s));
    std::vector<int> host(kElems);

    for (int it = 0; it < iterations; ++it) {
      poison(f, s);
      HGL_CHECK(hipGraphLaunch(exec, s));
      HGL_CHECK(hipMemcpyAsync(host.data(), f.out, f.bytes, hipMemcpyDeviceToHost, s));
      HGL_CHECK(hipStreamSynchronize(s));

      int bad = firstMismatch(host, bc.expected);
      if (bad >= 0) {
        ++failures;
        if (failures <= 3) {
          std::fprintf(stderr,
                       "[FAIL] boundary %s iteration %d element %d: expected %d, got "
                       "%d%s\n",
                       bc.name, it, bad, bc.expected, host[bad],
                       host[bad] == kPoison ? " (poison)" : "");
        }
        break;
      }
    }

    HGL_CHECK(hipStreamDestroy(s));
    HGL_CHECK(hipGraphExecDestroy(exec));
    HGL_CHECK(hipGraphDestroy(g));
    freeBuffers(f);
  }
  return failures;
}

void usage() {
  std::printf(
      "collapse_correctness\n\n"
      "  --iterations N   launches per case (default 200)\n"
      "  --help\n\n"
      "The gate path is chosen by the caller through DEBUG_HIP_GRAPH_MIN_OVERLAP\n"
      "(0 disables collapse, 2 is the shipped default). It is read once at\n"
      "hipGraphInstantiate, so the two paths need separate processes.\n");
}

}  // namespace

int main(int argc, char** argv) {
  int iterations = 200;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--help") {
      usage();
      return hgl::kPass;
    }
    if (a == "--iterations" && i + 1 < argc) {
      iterations = hgl::intArg("--iterations", argv[++i], 1, 1000000);
      continue;
    }
    std::fprintf(stderr, "[FAIL] unknown or incomplete argument: %s\n", a.c_str());
    usage();
    return hgl::kUsage;
  }

  hgl::requireGpu();

  const char* ov = std::getenv("DEBUG_HIP_GRAPH_MIN_OVERLAP");
  std::printf("gate: DEBUG_HIP_GRAPH_MIN_OVERLAP=%s arch=%s\n", ov ? ov : "(default)",
              hgl::archName().c_str());

  // Undelayed, and the only case reporting a launch time: the speedup ratio is taken
  // from here, and a spin inside the kernels would swamp it.
  double avg_launch_us = 0;
  int diamond_failures = runDiamond(iterations, 0, &avg_launch_us);
  hgl::Result("diamond")
      .add("iterations", iterations)
      .add("failures", diamond_failures)
      .add("launch_avg_us", avg_launch_us)
      .emit();

  // The same graphs again with every write delayed, which is what makes a dropped
  // dependency visible. Correctness only, so no timing is reported.
  const uint64_t verify_ticks = hgl::requireTicks(kVerifyUs);
  double ignored = 0;
  int delayed_failures = runDiamond(iterations, verify_ticks, &ignored);
  hgl::Result("diamond_delayed")
      .add("iterations", iterations)
      .add("delay_us", kVerifyUs)
      .add("failures", delayed_failures)
      .emit();

  int boundary_failures = runBoundary(iterations, verify_ticks);
  hgl::Result("boundary")
      .add("iterations", iterations)
      .add("delay_us", kVerifyUs)
      .add("failures", boundary_failures)
      .emit();

  int total = diamond_failures + delayed_failures + boundary_failures;
  if (total) {
    std::fprintf(stderr, "[FAIL] %d incorrect results\n", total);
    return hgl::kFail;
  }
  std::printf("[PASS] diamond and boundary correct over %d iterations\n", iterations);
  return hgl::kPass;
}

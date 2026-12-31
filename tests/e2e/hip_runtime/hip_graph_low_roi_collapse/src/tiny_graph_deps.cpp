// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Tiny kernels with dependencies.
//
// A fast stand-in for the PyFR shape. Builds graphs of ~4 us kernels whose
// dependencies force cross-stream sync when the collapse gate is off, then reports
// launch cost. The barrier evidence itself comes from the runtime's own
// "[hipGraph] BuildSyncPlan: N segments, M barrier packets, K completion signals"
// line, which the driver reads from a separate AMD_LOG_LEVEL=5 run.

#include "collapse_common.hpp"

#include <string>
#include <vector>

namespace {

struct Shape {
  const char* name;
  hipGraph_t (*build)(uint64_t, hgl::KernelSize);
};

hipGraph_t makeDiamond(uint64_t t, hgl::KernelSize k) { return hgl::buildDiamond(t, k); }
hipGraph_t makeFanOut(uint64_t t, hgl::KernelSize k) {
  return hgl::buildFanOutFanIn(8, t, k);
}
hipGraph_t makeMultiLevel(uint64_t t, hgl::KernelSize k) {
  // 4 levels keeps it under the runtime's max_dependency_level_ > 4 guard, so the ROI
  // gate rather than the depth guard decides.
  return hgl::buildMultiLevel(4, 4, t, k);
}
hipGraph_t makePyfr3(uint64_t t, hgl::KernelSize k) { return hgl::buildPyfrGraph3(t, k); }
hipGraph_t makePyfr5(uint64_t t, hgl::KernelSize k) { return hgl::buildPyfrGraph5(t, k); }

void usage() {
  std::printf(
      "tiny_graph_deps\n\n"
      "  --launches N     timed launches per shape (default 1000)\n"
      "  --warmup N       untimed launches first (default 50)\n"
      "  --micros N       per-kernel duration in whole us (default 4)\n"
      "  --help\n\n"
      "DEBUG_HIP_GRAPH_MIN_OVERLAP selects the gate path and is set by the caller.\n");
}

}  // namespace

int main(int argc, char** argv) {
  int launches = 1000;
  int warmup = 50;
  double micros = 4.0;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--help") {
      usage();
      return hgl::kPass;
    }
    if (a == "--launches" && i + 1 < argc) {
      launches = hgl::intArg("--launches", argv[++i], 1, 10000000);
      continue;
    }
    if (a == "--warmup" && i + 1 < argc) {
      warmup = hgl::intArg("--warmup", argv[++i], 0, 1000000);
      continue;
    }
    if (a == "--micros" && i + 1 < argc) {
      micros = hgl::intArg("--micros", argv[++i], 1, 1000);
      continue;
    }
    std::fprintf(stderr, "[FAIL] unknown or incomplete argument: %s\n", a.c_str());
    usage();
    return hgl::kUsage;
  }

  hgl::requireGpu();
  const uint64_t ticks = hgl::requireTicks(micros);

  const char* ov = std::getenv("DEBUG_HIP_GRAPH_MIN_OVERLAP");
  std::printf("gate: DEBUG_HIP_GRAPH_MIN_OVERLAP=%s arch=%s micros=%.1f\n",
              ov ? ov : "(default)", hgl::archName().c_str(), micros);

  const Shape shapes[] = {
      {"diamond", makeDiamond},
      {"fanout_fanin_8", makeFanOut},
      {"multilevel_4x4", makeMultiLevel},
      {"pyfr_graph_3", makePyfr3},
      {"pyfr_graph_5", makePyfr5},
  };

  hipStream_t stream{};
  HGL_CHECK(hipStreamCreate(&stream));
  hgl::KernelSize size;  // 1 block of 64: one occupancy pass, the launch-bound case

  for (const Shape& s : shapes) {
    hipGraph_t g = s.build(ticks, size);
    hipGraphExec_t exec{};
    HGL_CHECK(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0));

    hgl::LaunchStats stats = hgl::benchLaunch(exec, stream, warmup, launches);

    hgl::Result(s.name)
        .add("launches", launches)
        .add("micros", micros)
        .add("launch", stats)
        .emit();

    HGL_CHECK(hipGraphExecDestroy(exec));
    HGL_CHECK(hipGraphDestroy(g));
  }

  // graph_7 needs device buffers for its memcpy nodes, so it is built separately.
  {
    void *b1 = nullptr, *b2 = nullptr;
    HGL_CHECK(hipMalloc(&b1, 32768));
    HGL_CHECK(hipMalloc(&b2, 32768));
    hipGraph_t g = hgl::buildPyfrGraph7(ticks, b1, b2, size);
    hipGraphExec_t exec{};
    HGL_CHECK(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0));

    hgl::LaunchStats stats = hgl::benchLaunch(exec, stream, warmup, launches);
    hgl::Result("pyfr_graph_7")
        .add("launches", launches)
        .add("micros", micros)
        .add("launch", stats)
        .emit();

    HGL_CHECK(hipGraphExecDestroy(exec));
    HGL_CHECK(hipGraphDestroy(g));
    HGL_CHECK(hipFree(b1));
    HGL_CHECK(hipFree(b2));
  }

  HGL_CHECK(hipStreamDestroy(stream));
  return hgl::kPass;
}

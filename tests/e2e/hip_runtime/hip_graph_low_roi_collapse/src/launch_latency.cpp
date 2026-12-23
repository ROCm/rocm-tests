// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Raw hipGraphLaunch latency microbenchmark.
//
// Complex DAGs built from empty nodes and very short kernels, deliberately wider and
// deeper than tiny_graph_deps, run as a stress loop. Measures the launch call itself;
// a large fixed cost per launch is the signature of cross-stream barrier overhead.

#include "collapse_common.hpp"

#include <string>
#include <vector>

namespace {

// Parents of node w on each level, capped at kFanIn. Fully connecting the levels is
// not usable: the runtime walks one path per parent combination, so width 32 over 4
// levels yields ~32k segments. A small fan-in keeps the segment count linear and
// matches PyFR, whose nodes take one or two inputs.
constexpr int kFanIn = 2;

std::vector<hipGraphNode_t> parentsOf(const std::vector<hipGraphNode_t>& prev, int w) {
  std::vector<hipGraphNode_t> deps;
  if (prev.empty()) return deps;
  for (int k = 0; k < kFanIn; ++k) {
    deps.push_back(prev[static_cast<size_t>((w + k) % prev.size())]);
  }
  return deps;
}

// Empty nodes carry no device work at all, so what remains is pure submission cost.
hipGraph_t buildEmptyDag(int levels, int width) {
  hipGraph_t g{};
  HGL_CHECK(hipGraphCreate(&g, 0));
  std::vector<hipGraphNode_t> prev;
  for (int l = 0; l < levels; ++l) {
    std::vector<hipGraphNode_t> cur;
    cur.reserve(width);
    for (int w = 0; w < width; ++w) cur.push_back(hgl::addEmpty(g, parentsOf(prev, w)));
    prev = cur;
  }
  return g;
}

hipGraph_t buildTinyKernelDag(int levels, int width, uint64_t ticks) {
  hipGraph_t g{};
  HGL_CHECK(hipGraphCreate(&g, 0));
  hgl::KernelSize size;
  std::vector<hipGraphNode_t> prev;
  for (int l = 0; l < levels; ++l) {
    std::vector<hipGraphNode_t> cur;
    cur.reserve(width);
    for (int w = 0; w < width; ++w) {
      cur.push_back(hgl::addDelay(g, parentsOf(prev, w), size, ticks));
    }
    prev = cur;
  }
  return g;
}

struct Case {
  const char* name;
  int levels;
  int width;
  bool empty_nodes;
  double micros;
};

void usage() {
  std::printf(
      "launch_latency\n\n"
      "  --launches N   timed launches per case (default 2000)\n"
      "  --warmup N     untimed launches first (default 100)\n"
      "  --case NAME    run only this case\n"
      "  --list         print case names and exit\n"
      "  --help\n");
}

const Case kCases[] = {
    {"empty_4x8", 4, 8, true, 0},        {"empty_4x32", 4, 32, true, 0},
    {"empty_5x8", 5, 8, true, 0},        {"tiny1us_4x8", 4, 8, false, 1.0},
    {"tiny1us_4x32", 4, 32, false, 1.0}, {"tiny5us_4x16", 4, 16, false, 5.0},
};

}  // namespace

int main(int argc, char** argv) {
  int launches = 2000;
  int warmup = 100;
  std::string only;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--help") {
      usage();
      return hgl::kPass;
    }
    if (a == "--list") {
      for (const Case& c : kCases) std::printf("%s\n", c.name);
      return hgl::kPass;
    }
    if (a == "--case" && i + 1 < argc) {
      only = argv[++i];
      continue;
    }
    if (a == "--launches" && i + 1 < argc) {
      launches = hgl::intArg("--launches", argv[++i], 1, 10000000);
      continue;
    }
    if (a == "--warmup" && i + 1 < argc) {
      warmup = hgl::intArg("--warmup", argv[++i], 0, 1000000);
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

  hipStream_t stream{};
  HGL_CHECK(hipStreamCreate(&stream));

  bool ran = false;
  for (const Case& c : kCases) {
    if (!only.empty() && only != c.name) continue;
    ran = true;
    uint64_t ticks = c.empty_nodes ? 0 : hgl::requireTicks(c.micros);
    hipGraph_t g = c.empty_nodes ? buildEmptyDag(c.levels, c.width)
                                 : buildTinyKernelDag(c.levels, c.width, ticks);

    hipGraphExec_t exec{};
    HGL_CHECK(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0));

    hgl::LaunchStats stats = hgl::benchLaunch(exec, stream, warmup, launches);

    hgl::Result(c.name)
        .add("nodes", c.levels * c.width)
        .add("levels", c.levels)
        .add("width", c.width)
        .add("micros", c.micros)
        .add("launches", launches)
        .add("launch", stats)
        .emit();

    HGL_CHECK(hipGraphExecDestroy(exec));
    HGL_CHECK(hipGraphDestroy(g));
  }

  HGL_CHECK(hipStreamDestroy(stream));
  if (!ran) {
    std::fprintf(stderr, "[FAIL] no case named '%s'\n", only.c_str());
    return hgl::kUsage;
  }
  return hgl::kPass;
}

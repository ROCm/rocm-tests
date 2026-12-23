// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Does the heuristic collapse the graphs it should, and leave alone the ones it should
// not?
//
// One shape per process, so the single "[hipGraph] Single-stream gate:" line the
// driver reads from the log belongs unambiguously to this graph.
//
// Expectations follow the runtime's own logic (hip_graph_internal.cpp):
//   - fewer than 2 segments, or zero sync cost -> the gate returns before deciding and
//     prints nothing. Reported as "no_decision", which is correct, not a failure.
//   - max_dependency_level_ > 4 -> SelectStreamAssignment skips collapse outright.
//   - otherwise collapse when parallel_slack < min_overlap * sync_cost. Work is counted
//     in occupancy passes, so "heavy" means a large grid, not a long kernel.

#include "collapse_common.hpp"

#include <string>
#include <vector>

namespace {

// Sized past one full machine occupancy pass so each node weighs more than 1 and the
// slack outgrows the collapse threshold.
hgl::KernelSize heavySize() {
  size_t machine = hgl::machineThreads();
  hgl::KernelSize k;
  k.block = dim3(1024);
  // Four occupancy passes per node.
  size_t blocks = (machine * 4 + 1023) / 1024;
  k.grid = dim3(static_cast<unsigned>(blocks));
  return k;
}

struct Shape {
  const char* name;
  const char* expect;  // collapse | keep | no_decision
  const char* why;
};

const Shape kShapes[] = {
    {"tiny_chain_8", "no_decision", "a linear chain is one execution path, so there is "
                                    "one segment and nothing to collapse"},
    {"tiny_diamond", "collapse", "two branches of one-pass work, sync cost dominates"},
    {"tiny_fanout_8", "collapse", "eight tiny branches, slack still below threshold"},
    {"tiny_multilevel_4x4", "collapse", "wide but all one-pass work"},
    {"pyfr_graph_3", "collapse", "the 17-node PyFR-style shape"},
    {"pyfr_graph_5", "collapse", "the 4-node PyFR-style shape"},
    {"heavy_fanout_8", "keep", "eight large-grid branches, slack outgrows sync cost"},
    {"deep_chain_6x2", "keep", "max_dependency_level_ > 4 trips the depth guard"},
};

hipGraph_t build(const std::string& name, uint64_t ticks) {
  hgl::KernelSize tiny;
  if (name == "tiny_chain_8") return hgl::buildChain(8, ticks, tiny);
  if (name == "tiny_diamond") return hgl::buildDiamond(ticks, tiny);
  if (name == "tiny_fanout_8") return hgl::buildFanOutFanIn(8, ticks, tiny);
  if (name == "tiny_multilevel_4x4") return hgl::buildMultiLevel(4, 4, ticks, tiny);
  if (name == "pyfr_graph_3") return hgl::buildPyfrGraph3(ticks, tiny);
  if (name == "pyfr_graph_5") return hgl::buildPyfrGraph5(ticks, tiny);
  if (name == "heavy_fanout_8") return hgl::buildFanOutFanIn(8, ticks, heavySize());
  if (name == "deep_chain_6x2") return hgl::buildMultiLevel(6, 2, ticks, tiny);
  return nullptr;
}

void usage() {
  std::printf("topology_collapse\n\n"
              "  --shape NAME    one of:\n");
  for (const Shape& s : kShapes) {
    std::printf("                    %-22s expect %-12s %s\n", s.name, s.expect, s.why);
  }
  std::printf("  --list          print shape names, one per line\n"
              "  --launches N    timed launches (default 200)\n"
              "  --help\n");
}

}  // namespace

int main(int argc, char** argv) {
  std::string shape;
  int launches = 200;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--help") {
      usage();
      return hgl::kPass;
    }
    if (a == "--list") {
      for (const Shape& s : kShapes) std::printf("%s\n", s.name);
      return hgl::kPass;
    }
    if (a == "--shape" && i + 1 < argc) {
      shape = argv[++i];
      continue;
    }
    if (a == "--launches" && i + 1 < argc) {
      launches = hgl::intArg("--launches", argv[++i], 1, 1000000);
      continue;
    }
    std::fprintf(stderr, "[FAIL] unknown or incomplete argument: %s\n", a.c_str());
    usage();
    return hgl::kUsage;
  }

  if (shape.empty()) {
    std::fprintf(stderr, "[FAIL] --shape is required\n");
    usage();
    return hgl::kUsage;
  }

  const Shape* meta = nullptr;
  for (const Shape& s : kShapes) {
    if (shape == s.name) meta = &s;
  }
  if (!meta) {
    std::fprintf(stderr, "[FAIL] unknown shape: %s\n", shape.c_str());
    return hgl::kUsage;
  }

  hgl::requireGpu();
  const uint64_t ticks = hgl::requireTicks(4.0);

  hipGraph_t g = build(shape, ticks);
  if (!g) {
    std::fprintf(stderr, "[FAIL] no builder for shape %s\n", shape.c_str());
    return hgl::kFail;
  }

  hipGraphExec_t exec{};
  HGL_CHECK(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0));

  hipStream_t stream{};
  HGL_CHECK(hipStreamCreate(&stream));
  hgl::LaunchStats stats = hgl::benchLaunch(exec, stream, 20, launches);

  hgl::Result(shape)
      .add("expect", std::string(meta->expect))
      .add("machine_threads", hgl::machineThreads())
      .add("launches", launches)
      .add("launch", stats)
      .emit();

  HGL_CHECK(hipStreamDestroy(stream));
  HGL_CHECK(hipGraphExecDestroy(exec));
  HGL_CHECK(hipGraphDestroy(g));
  return hgl::kPass;
}

// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Barrier-packet cost.
//
// Sweeps branch count against kernel granularity across three topologies, verifying
// ordering at every point and timing each one. Branch count stands in for segment
// count: each independent branch is its own execution path, and the runtime makes one
// segment per path (CreateSegmentsFromPaths in hip_graph_internal.cpp).
//
// Ordering oracle: every branch writes its own index, the join sums them. The sum is
// only correct if all branches completed before the join ran.

#include "collapse_common.hpp"

#include <string>
#include <vector>

namespace {

constexpr int kElems = 256;
constexpr int kBlock = 64;
constexpr int kGrid = (kElems + kBlock - 1) / kBlock;
constexpr int kPoison = static_cast<int>(0xFFFFFFFF);

// Spin first, write second. The other order leaves the slot correct for the whole
// spin, so a join that starts mid-branch still sums correctly and the ordering check
// only catches a join starting before the branch starts at all.
__global__ void writeIndex(int* slots, int index, int value, int n, uint64_t ticks) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (ticks) {
    uint64_t t0 = wall_clock64();
    while (static_cast<uint64_t>(wall_clock64()) - t0 < ticks) {
    }
  }
  if (i == 0) slots[index] = value;
  (void)n;
}

__global__ void sumSlots(const int* slots, int* out, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) {
    int acc = 0;
    for (int k = 0; k < count; ++k) acc += slots[k];
    *out = acc;
  }
}

hipGraphNode_t addWriter(hipGraph_t g, const std::vector<hipGraphNode_t>& deps,
                         int* slots, int index, int value, uint64_t ticks) {
  hipKernelNodeParams p{};
  p.func = reinterpret_cast<void*>(writeIndex);
  p.gridDim = dim3(kGrid);
  p.blockDim = dim3(kBlock);
  p.sharedMemBytes = 0;
  int n = kElems;
  void* args[] = {&slots, &index, &value, &n, &ticks};
  p.kernelParams = args;
  hipGraphNode_t node{};
  HGL_CHECK(hipGraphAddKernelNode(&node, g, deps.empty() ? nullptr : deps.data(),
                                  deps.size(), &p));
  return node;
}

hipGraphNode_t addSummer(hipGraph_t g, const std::vector<hipGraphNode_t>& deps,
                         int* slots, int* out, int count) {
  hipKernelNodeParams p{};
  p.func = reinterpret_cast<void*>(sumSlots);
  p.gridDim = dim3(1);
  p.blockDim = dim3(kBlock);
  p.sharedMemBytes = 0;
  void* args[] = {&slots, &out, &count};
  p.kernelParams = args;
  hipGraphNode_t node{};
  HGL_CHECK(hipGraphAddKernelNode(&node, g, deps.empty() ? nullptr : deps.data(),
                                  deps.size(), &p));
  return node;
}

enum class Topo { kFanOutFanIn, kDiamondChain, kChain };

const char* topoName(Topo t) {
  switch (t) {
    case Topo::kFanOutFanIn: return "fanout_fanin";
    case Topo::kDiamondChain: return "diamond_chain";
    case Topo::kChain: return "chain";
  }
  return "?";
}

// Returns the graph and the expected sum.
hipGraph_t buildSweep(Topo topo, int branches, uint64_t ticks, int* slots, int* out,
                      int* expected) {
  hipGraph_t g{};
  HGL_CHECK(hipGraphCreate(&g, 0));
  std::vector<hipGraphNode_t> tails;

  switch (topo) {
    case Topo::kFanOutFanIn: {
      for (int i = 0; i < branches; ++i)
        tails.push_back(addWriter(g, {}, slots, i, i, ticks));
      break;
    }
    case Topo::kDiamondChain: {
      // Each branch is a two-node chain, so the join's predecessors sit further apart.
      // The two write different values, so losing the dependency between them leaves
      // the wrong one behind. Writing the same value would hide that: the slot would
      // end correct whichever order they ran in.
      for (int i = 0; i < branches; ++i) {
        hipGraphNode_t first = addWriter(g, {}, slots, i, i + branches, ticks);
        tails.push_back(addWriter(g, {first}, slots, i, i, ticks));
      }
      break;
    }
    case Topo::kChain: {
      std::vector<hipGraphNode_t> prev;
      for (int i = 0; i < branches; ++i) {
        hipGraphNode_t n = addWriter(g, prev, slots, i, i, ticks);
        prev = {n};
      }
      tails = prev;
      break;
    }
  }

  addSummer(g, tails, slots, out, branches);
  *expected = branches * (branches - 1) / 2;
  return g;
}

void usage() {
  std::printf(
      "barrier_cost_sweep\n\n"
      "  --launches N   timed launches per point (default 300)\n"
      "  --help\n\n"
      "Sweeps branch counts 1,2,4,8,16,32 against 1/4/10/50 us kernels across\n"
      "fanout_fanin, diamond_chain and chain. Verifies ordering at every point.\n");
}

}  // namespace

int main(int argc, char** argv) {
  int launches = 300;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--help") {
      usage();
      return hgl::kPass;
    }
    if (a == "--launches" && i + 1 < argc) {
      launches = hgl::intArg("--launches", argv[++i], 1, 1000000);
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

  const int branch_counts[] = {1, 2, 4, 8, 16, 32};
  const double granularities[] = {1.0, 4.0, 10.0, 50.0};
  const Topo topos[] = {Topo::kFanOutFanIn, Topo::kDiamondChain, Topo::kChain};

  int* slots = nullptr;
  int* out = nullptr;
  HGL_CHECK(hipMalloc(&slots, kElems * sizeof(int)));
  HGL_CHECK(hipMalloc(&out, sizeof(int)));

  hipStream_t stream{};
  HGL_CHECK(hipStreamCreate(&stream));

  int ordering_failures = 0;

  for (Topo topo : topos) {
    for (double us : granularities) {
      uint64_t ticks = hgl::requireTicks(us);
      for (int branches : branch_counts) {
        int expected = 0;
        hipGraph_t g = buildSweep(topo, branches, ticks, slots, out, &expected);
        hipGraphExec_t exec{};
        HGL_CHECK(hipGraphInstantiate(&exec, g, nullptr, nullptr, 0));

        // Ordering check first, on a poisoned buffer, before any timing.
        HGL_CHECK(hipMemsetAsync(slots, 0xFF, kElems * sizeof(int), stream));
        HGL_CHECK(hipMemsetAsync(out, 0xFF, sizeof(int), stream));
        HGL_CHECK(hipGraphLaunch(exec, stream));
        int host_out = 0;
        HGL_CHECK(hipMemcpyAsync(&host_out, out, sizeof(int), hipMemcpyDeviceToHost,
                                 stream));
        HGL_CHECK(hipStreamSynchronize(stream));

        bool ordered = (host_out == expected);
        if (!ordered) {
          ++ordering_failures;
          std::fprintf(stderr,
                       "[FAIL] ordering %s branches=%d us=%.0f: expected sum %d, got "
                       "%d%s\n",
                       topoName(topo), branches, us, expected, host_out,
                       host_out == kPoison ? " (poison: join ran before branches)" : "");
        }

        hgl::LaunchStats stats = hgl::benchLaunch(exec, stream, 20, launches);

        hgl::Result("sweep")
            .add("topology", std::string(topoName(topo)))
            .add("branches", branches)
            .add("micros", us)
            .add("ordered", ordered)
            .add("launches", launches)
            .add("launch", stats)
            .emit();

        HGL_CHECK(hipGraphExecDestroy(exec));
        HGL_CHECK(hipGraphDestroy(g));
      }
    }
  }

  HGL_CHECK(hipStreamDestroy(stream));
  HGL_CHECK(hipFree(slots));
  HGL_CHECK(hipFree(out));

  if (ordering_failures) {
    std::fprintf(stderr, "[FAIL] %d sweep points produced out-of-order results\n",
                 ordering_failures);
    return hgl::kFail;
  }
  std::printf("[PASS] ordering held at every sweep point\n");
  return hgl::kPass;
}

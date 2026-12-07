// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace ifoe {

/** Collective operation exercised by the benchmark. */
enum class Collective { kAllReduce, kAllGather };

/** User-controlled benchmark settings parsed from command-line arguments. */
struct BenchmarkConfig {
  std::filesystem::path topology_file;
  std::filesystem::path output_file{"ifoe_result.json"};
  std::string group{"all"};
  std::string expected_xrsec{"any"};
  Collective collective{Collective::kAllGather};
  std::size_t min_bytes{1ULL << 30};
  std::size_t max_bytes{16ULL << 30};
  unsigned int factor{2};
  int warmup_iterations{2};
  int measured_iterations{5};
  double min_bus_bandwidth_gbps{80.0};
  double theoretical_bandwidth_gbps{0.0};
  double min_efficiency_percent{80.0};
};

/** Bind one MPI rank to a host, tray, and process-visible GPU ordinal. */
struct RankPlacement {
  std::string host;
  std::string tray_id;
  int gpu_id{-1};
};

/** Relevant fields loaded from the topology JSON contract. */
struct TopologyConfig {
  std::string name;
  std::string xrsec;
  std::string fabric_switch;
  std::string port_mode;
  int total_gpu_count{0};
  int selected_rank_count{0};
  std::vector<RankPlacement> placements;
};

/** Parse, validate, and return all benchmark command-line options. */
BenchmarkConfig parseArguments(int argc, char** argv);

/** Load the selected topology/group and enforce the versioned JSON contract. */
TopologyConfig loadTopology(const BenchmarkConfig& config);

/** Return a stable display/JSON name for a collective. */
const char* collectiveName(Collective collective);

/** Print supported command-line options. */
void printUsage(const char* program);

}  // namespace ifoe

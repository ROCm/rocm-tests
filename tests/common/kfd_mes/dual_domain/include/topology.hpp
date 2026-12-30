// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "check.hpp"

#include <cstdint>
#include <string>
#include <vector>

struct ComputeNode {
  int node_id = -1;
  std::uint64_t unique_id = 0;
  std::uint64_t simd_count = 0;
  std::uint64_t simd_per_cu = 0;
  std::uint64_t cu_count = 0;
  std::uint64_t drm_render_minor = 0;
  std::uint64_t location_id = 0;
  std::uint64_t domain = 0;
  std::uint64_t device_id = 0;
  std::uint64_t num_xcc = 0;
  std::uint64_t gfx_target_version = 0;
};

struct TopologySnapshot {
  std::vector<ComputeNode> compute_nodes;
  int cpu_node_count = 0;
};

enum class TopologyReadStatus { Ok, NotPresent, Error };

TopologyReadStatus read_topology(TopologySnapshot* snapshot, std::string* error);

std::string format_topology(const TopologySnapshot& snapshot);

std::vector<CheckResult> validate_topology(const TopologySnapshot& snapshot,
                                           int expected_nodes,
                                           int expected_cus_per_node);

// Each physical GPU must expose exactly two compute nodes that share a location or PCI domain.
std::vector<CheckResult> validate_dpx_pairs(const TopologySnapshot& snapshot, int physical_gpus);

std::vector<CheckResult> compare_topology(const TopologySnapshot& before,
                                          const TopologySnapshot& after);

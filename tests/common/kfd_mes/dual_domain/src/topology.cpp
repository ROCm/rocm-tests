// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "topology.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <unordered_map>

namespace {

constexpr const char* kNodesDir = "/sys/class/kfd/kfd/topology/nodes";

std::uint64_t parse_u64(const std::string& text, bool* ok) {
  if (text.empty()) {
    *ok = false;
    return 0;
  }
  char* end = nullptr;
  const unsigned long long value = std::strtoull(text.c_str(), &end, 10);
  if (end == text.c_str() || *end != '\0') {
    *ok = false;
    return 0;
  }
  *ok = true;
  return static_cast<std::uint64_t>(value);
}

bool read_properties(const std::filesystem::path& path,
                     std::unordered_map<std::string, std::uint64_t>* fields,
                     std::string* error) {
  std::ifstream input(path);
  if (!input) {
    *error = "cannot read " + path.string();
    return false;
  }
  std::string key;
  std::string value;
  while (input >> key >> value) {
    bool ok = false;
    const std::uint64_t parsed = parse_u64(value, &ok);
    if (!ok) {
      *error = "non-integer property " + key + " in " + path.string();
      return false;
    }
    (*fields)[key] = parsed;
  }
  return true;
}

std::uint64_t require_field(const std::unordered_map<std::string, std::uint64_t>& fields,
                            const std::string& key,
                            const std::filesystem::path& path,
                            std::string* error) {
  const auto it = fields.find(key);
  if (it == fields.end()) {
    *error = "missing " + key + " in " + path.string();
    return 0;
  }
  return it->second;
}

}  // namespace

TopologyReadStatus read_topology(TopologySnapshot* snapshot, std::string* error) {
  error->clear();
  snapshot->compute_nodes.clear();
  snapshot->cpu_node_count = 0;

  std::error_code exists_error;
  if (!std::filesystem::exists(kNodesDir, exists_error) || exists_error) {
    *error = std::string(kNodesDir) + " is not present";
    return TopologyReadStatus::NotPresent;
  }

  std::vector<int> node_ids;
  for (const auto& entry : std::filesystem::directory_iterator(kNodesDir)) {
    const std::string name = entry.path().filename().string();
    if (name.empty() ||
        !std::all_of(name.begin(), name.end(), [](unsigned char ch) { return std::isdigit(ch) != 0; })) {
      continue;
    }
    node_ids.push_back(std::stoi(name));
  }
  std::sort(node_ids.begin(), node_ids.end());

  for (const int node_id : node_ids) {
    const std::filesystem::path prop_path =
        std::filesystem::path(kNodesDir) / std::to_string(node_id) / "properties";
    std::unordered_map<std::string, std::uint64_t> fields;
    if (!read_properties(prop_path, &fields, error)) {
      return TopologyReadStatus::Error;
    }

    const auto simd_it = fields.find("simd_count");
    if (simd_it == fields.end()) {
      *error = "missing simd_count in " + prop_path.string();
      return TopologyReadStatus::Error;
    }
    if (simd_it->second == 0) {
      snapshot->cpu_node_count += 1;
      continue;
    }

    ComputeNode node;
    node.node_id = node_id;
    node.simd_count = simd_it->second;
    node.simd_per_cu = require_field(fields, "simd_per_cu", prop_path, error);
    node.unique_id = require_field(fields, "unique_id", prop_path, error);
    node.drm_render_minor = require_field(fields, "drm_render_minor", prop_path, error);
    node.location_id = require_field(fields, "location_id", prop_path, error);
    node.domain = require_field(fields, "domain", prop_path, error);
    node.device_id = require_field(fields, "device_id", prop_path, error);
    node.num_xcc = require_field(fields, "num_xcc", prop_path, error);
    node.gfx_target_version = require_field(fields, "gfx_target_version", prop_path, error);
    if (!error->empty()) {
      return TopologyReadStatus::Error;
    }
    if (node.simd_per_cu == 0 || (node.simd_count % node.simd_per_cu) != 0) {
      *error = "node " + std::to_string(node_id) +
               " has simd_count that is not divisible by simd_per_cu";
      return TopologyReadStatus::Error;
    }
    node.cu_count = node.simd_count / node.simd_per_cu;
    snapshot->compute_nodes.push_back(node);
  }

  return TopologyReadStatus::Ok;
}

std::string format_topology(const TopologySnapshot& snapshot) {
  std::ostringstream out;
  out << "cpu_nodes " << snapshot.cpu_node_count << "\n";
  out << "compute_nodes " << snapshot.compute_nodes.size() << "\n";
  for (const ComputeNode& node : snapshot.compute_nodes) {
    out << "node " << node.node_id << " unique_id " << node.unique_id << " domain " << node.domain
        << " drm_render_minor " << node.drm_render_minor << " device_id " << node.device_id
        << " location_id " << node.location_id << " simd_count " << node.simd_count
        << " simd_per_cu " << node.simd_per_cu << " cu_count " << node.cu_count << " num_xcc "
        << node.num_xcc << " gfx_target_version " << node.gfx_target_version << "\n";
  }
  return out.str();
}

std::vector<CheckResult> validate_topology(const TopologySnapshot& snapshot,
                                           int expected_gpus,
                                           int expected_cus_per_node) {
  std::vector<CheckResult> checks;
  const bool count_ok =
      static_cast<int>(snapshot.compute_nodes.size()) == expected_gpus;
  checks.push_back(
      {"KFD compute node count", count_ok,
       "found " + std::to_string(snapshot.compute_nodes.size()) + " compute nodes (simd_count > 0), expected " +
           std::to_string(expected_gpus) + "; cpu nodes " + std::to_string(snapshot.cpu_node_count)});

  if (snapshot.compute_nodes.empty()) {
    return checks;
  }

  const ComputeNode& first = snapshot.compute_nodes.front();
  bool homogeneous = true;
  bool ids_unique = true;
  std::vector<std::uint64_t> seen_ids;
  for (const ComputeNode& node : snapshot.compute_nodes) {
    const bool cu_ok = node.cu_count == static_cast<std::uint64_t>(expected_cus_per_node);
    const bool simd_ok = node.simd_count == node.cu_count * node.simd_per_cu;
    checks.push_back(
        {"CU count on KFD node " + std::to_string(node.node_id), cu_ok && simd_ok,
         "simd_count " + std::to_string(node.simd_count) + " / simd_per_cu " +
             std::to_string(node.simd_per_cu) + " = " + std::to_string(node.cu_count) +
             " CUs, expected " + std::to_string(expected_cus_per_node)});
    if (node.device_id != first.device_id || node.num_xcc != first.num_xcc ||
        node.gfx_target_version != first.gfx_target_version) {
      homogeneous = false;
    }
    if (std::find(seen_ids.begin(), seen_ids.end(), node.unique_id) != seen_ids.end()) {
      ids_unique = false;
    }
    seen_ids.push_back(node.unique_id);
  }

  checks.push_back({"Compute nodes are unique and homogeneous", ids_unique && homogeneous,
                    "device_id " + std::to_string(first.device_id) + " num_xcc " +
                        std::to_string(first.num_xcc) + " gfx_target_version " +
                        std::to_string(first.gfx_target_version)});
  return checks;
}

namespace {

bool pairs_ok(const std::map<std::uint64_t, std::vector<const ComputeNode*>>& groups,
              int physical_gpus,
              std::string* detail) {
  if (static_cast<int>(groups.size()) != physical_gpus) {
    return false;
  }
  std::ostringstream out;
  for (const auto& group : groups) {
    if (group.second.size() != 2) {
      return false;
    }
    const ComputeNode* left = group.second[0];
    const ComputeNode* right = group.second[1];
    if (left->cu_count != right->cu_count || left->num_xcc != right->num_xcc ||
        left->device_id != right->device_id || left->gfx_target_version != right->gfx_target_version ||
        left->drm_render_minor == right->drm_render_minor || left->unique_id == right->unique_id) {
      return false;
    }
    out << "key " << group.first << " nodes " << left->node_id << "," << right->node_id << " ";
  }
  *detail = out.str();
  return true;
}

}  // namespace

std::vector<CheckResult> validate_dpx_pairs(const TopologySnapshot& snapshot, int physical_gpus) {
  std::vector<CheckResult> checks;
  std::map<std::uint64_t, std::vector<const ComputeNode*>> by_location;
  std::map<std::uint64_t, std::vector<const ComputeNode*>> by_domain;
  for (const ComputeNode& node : snapshot.compute_nodes) {
    by_location[node.location_id].push_back(&node);
    by_domain[node.domain].push_back(&node);
  }
  std::string location_detail;
  std::string domain_detail;
  const bool location_pairs = pairs_ok(by_location, physical_gpus, &location_detail);
  const bool domain_pairs = pairs_ok(by_domain, physical_gpus, &domain_detail);
  std::ostringstream detail;
  if (location_pairs) {
    detail << "paired by location_id " << location_detail;
  } else if (domain_pairs) {
    detail << "paired by pci domain " << domain_detail;
  } else {
    detail << "need " << physical_gpus
           << " physical GPUs with exactly 2 compute nodes each. location groups "
           << by_location.size() << " domain groups " << by_domain.size();
  }
  checks.push_back({"Each physical GPU exposes two DPX nodes", location_pairs || domain_pairs,
                    detail.str()});
  return checks;
}

std::vector<CheckResult> compare_topology(const TopologySnapshot& before,
                                          const TopologySnapshot& after) {
  std::vector<CheckResult> checks;
  bool same = before.compute_nodes.size() == after.compute_nodes.size();
  if (same) {
    for (const ComputeNode& left : before.compute_nodes) {
      const auto it = std::find_if(after.compute_nodes.begin(), after.compute_nodes.end(),
                                   [&](const ComputeNode& right) {
                                     return right.unique_id == left.unique_id;
                                   });
      if (it == after.compute_nodes.end() || it->cu_count != left.cu_count ||
          it->simd_count != left.simd_count || it->drm_render_minor != left.drm_render_minor ||
          it->domain != left.domain || it->num_xcc != left.num_xcc ||
          it->node_id != left.node_id) {
        same = false;
        break;
      }
    }
  }
  checks.push_back({"KFD topology stable across the run", same,
                    "compute nodes before " + std::to_string(before.compute_nodes.size()) +
                        ", after " + std::to_string(after.compute_nodes.size())});
  return checks;
}

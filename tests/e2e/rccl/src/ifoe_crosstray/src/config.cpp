// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "config.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace ifoe {
namespace {

/** Parse a positive byte size with an optional binary K/M/G suffix. */
std::size_t parseBytes(std::string value) {
  if (value.empty()) {
    throw std::invalid_argument("byte size cannot be empty");
  }
  std::size_t multiplier = 1;
  const char suffix =
      static_cast<char>(std::toupper(static_cast<unsigned char>(value.back())));
  if (suffix == 'K' || suffix == 'M' || suffix == 'G') {
    value.pop_back();
    multiplier = suffix == 'K' ? 1ULL << 10
                 : suffix == 'M' ? 1ULL << 20
                                 : 1ULL << 30;
  }
  std::size_t parsed_length = 0;
  const auto number = std::stoull(value, &parsed_length);
  if (parsed_length != value.size() || number == 0 ||
      number > SIZE_MAX / multiplier) {
    throw std::invalid_argument(
        "byte size must be a whole number with optional K/M/G suffix");
  }
  return static_cast<std::size_t>(number * multiplier);
}

/** Read the value following an option or report a precise usage error. */
std::string optionValue(int& index, int argc, char** argv) {
  if (++index >= argc) {
    throw std::invalid_argument(std::string("missing value for ") +
                                argv[index - 1]);
  }
  return argv[index];
}

/** Convert a positive integer option with a meaningful field name. */
int positiveInteger(const std::string& value, const char* name) {
  std::size_t parsed_length = 0;
  const auto parsed = std::stoll(value, &parsed_length);
  if (parsed_length != value.size() || parsed <= 0 || parsed > INT_MAX) {
    throw std::invalid_argument(std::string(name) + " must be a positive integer");
  }
  return static_cast<int>(parsed);
}

double parseFiniteNumber(const std::string& value, const char* name) {
  std::size_t parsed_length = 0;
  const double parsed = std::stod(value, &parsed_length);
  if (parsed_length != value.size() || !std::isfinite(parsed)) {
    throw std::invalid_argument(std::string(name) + " must be a finite number");
  }
  return parsed;
}

}  // namespace

const char* collectiveName(Collective collective) {
  return collective == Collective::kAllReduce ? "allreduce" : "allgather";
}

void printUsage(const char* program) {
  std::cout
      << "Usage: " << program << " --topology-file FILE [options]\n"
      << "  --collective allreduce|allgather   default allgather\n"
      << "  --group all|tray1|tray2\n"
      << "  --min-bytes SIZE        default 1G\n"
      << "  --max-bytes SIZE        default 16G\n"
      << "  --factor N              geometric size multiplier\n"
      << "  --warmups N             warmup collective count\n"
      << "  --iterations N          measured collective count\n"
      << "  --min-bus-bw GBPS       default 80; GB/s, not Gbit/s\n"
      << "  --theoretical-bw GBPS   required for 4/8-GPU runs\n"
      << "  --min-efficiency PCT    default 80\n"
      << "  --expected-xrsec any|on|off\n"
      << "  --output FILE\n";
}

BenchmarkConfig parseArguments(int argc, char** argv) {
  BenchmarkConfig config;
  for (int index = 1; index < argc; ++index) {
    const std::string option = argv[index];
    if (option == "--help" || option == "-h") {
      printUsage(argv[0]);
      std::exit(0);
    } else if (option == "--topology-file") {
      config.topology_file = optionValue(index, argc, argv);
    } else if (option == "--output") {
      config.output_file = optionValue(index, argc, argv);
    } else if (option == "--group") {
      config.group = optionValue(index, argc, argv);
    } else if (option == "--expected-xrsec") {
      config.expected_xrsec = optionValue(index, argc, argv);
    } else if (option == "--collective") {
      const auto value = optionValue(index, argc, argv);
      if (value == "allreduce") {
        config.collective = Collective::kAllReduce;
      } else if (value == "allgather") {
        config.collective = Collective::kAllGather;
      } else {
        throw std::invalid_argument("--collective must be allreduce or allgather");
      }
    } else if (option == "--min-bytes") {
      config.min_bytes = parseBytes(optionValue(index, argc, argv));
    } else if (option == "--max-bytes") {
      config.max_bytes = parseBytes(optionValue(index, argc, argv));
    } else if (option == "--factor") {
      config.factor = static_cast<unsigned int>(
          positiveInteger(optionValue(index, argc, argv), "--factor"));
    } else if (option == "--warmups") {
      config.warmup_iterations =
          positiveInteger(optionValue(index, argc, argv), "--warmups");
    } else if (option == "--iterations") {
      config.measured_iterations =
          positiveInteger(optionValue(index, argc, argv), "--iterations");
    } else if (option == "--min-bus-bw") {
      config.min_bus_bandwidth_gbps =
          parseFiniteNumber(optionValue(index, argc, argv), "--min-bus-bw");
    } else if (option == "--theoretical-bw") {
      config.theoretical_bandwidth_gbps =
          parseFiniteNumber(optionValue(index, argc, argv), "--theoretical-bw");
    } else if (option == "--min-efficiency") {
      config.min_efficiency_percent =
          parseFiniteNumber(optionValue(index, argc, argv), "--min-efficiency");
    } else {
      throw std::invalid_argument("unknown option: " + option);
    }
  }

  if (config.topology_file.empty()) {
    throw std::invalid_argument("--topology-file is required");
  }
  if (config.min_bytes > config.max_bytes || config.factor < 2) {
    throw std::invalid_argument("require min-bytes <= max-bytes and factor >= 2");
  }
  if (config.expected_xrsec != "any" && config.expected_xrsec != "on" &&
      config.expected_xrsec != "off") {
    throw std::invalid_argument("--expected-xrsec must be any, on, or off");
  }
  if (!std::isfinite(config.min_bus_bandwidth_gbps) ||
      config.min_bus_bandwidth_gbps < 0.0 ||
      !std::isfinite(config.theoretical_bandwidth_gbps) ||
      config.theoretical_bandwidth_gbps < 0.0 ||
      !std::isfinite(config.min_efficiency_percent) ||
      config.min_efficiency_percent < 0.0 ||
      config.min_efficiency_percent > 100.0) {
    throw std::invalid_argument("bandwidth thresholds must be finite and non-negative");
  }
  return config;
}

TopologyConfig loadTopology(const BenchmarkConfig& config) {
  std::ifstream stream(config.topology_file);
  if (!stream) {
    throw std::runtime_error("cannot open topology file: " +
                             config.topology_file.string());
  }
  nlohmann::json document;
  stream >> document;

  if (document.value("schema_version", "") != "2.0") {
    throw std::runtime_error("topology schema_version must be 2.0");
  }
  const std::string name = document.value("topology", "");
  if (name != "1P1G" && name != "1P4G" && name != "2x1P4G") {
    throw std::runtime_error("unsupported topology: " + name);
  }
  if (!document.contains("groups") ||
      !document["groups"].contains(config.group) ||
      !document["groups"][config.group].is_array()) {
    throw std::runtime_error("topology has no group named " + config.group);
  }

  TopologyConfig topology;
  topology.name = name;
  topology.xrsec =
      document.value("ifoe", nlohmann::json::object()).value("xrsec", "unknown");
  topology.fabric_switch =
      document.value("fabric", nlohmann::json::object()).value("switch", "");
  topology.port_mode =
      document.value("fabric", nlohmann::json::object()).value("port_mode", "");
  topology.total_gpu_count = document.value("gpu_count", 0);
  topology.selected_rank_count =
      static_cast<int>(document["groups"][config.group].size());
  for (const auto& item : document["groups"][config.group]) {
    RankPlacement placement{
        item.value("host", ""),
        item.value("tray_id", ""),
        item.value("gpu_id", -1),
    };
    if (placement.host.empty() || placement.tray_id.empty() ||
        placement.gpu_id < 0) {
      throw std::runtime_error("topology group contains an invalid rank placement");
    }
    topology.placements.push_back(std::move(placement));
  }
  if (topology.selected_rank_count <= 0 || topology.total_gpu_count <= 0) {
    throw std::runtime_error("topology GPU/rank counts must be positive");
  }
  if (topology.fabric_switch != "TH6" || topology.port_mode != "2x400GE") {
    throw std::runtime_error(
        "this test requires fabric.switch=TH6 and port_mode=2x400GE");
  }
  if (config.expected_xrsec != "any" &&
      topology.xrsec != config.expected_xrsec) {
    throw std::runtime_error("XRSEC mismatch: expected " +
                             config.expected_xrsec + ", topology reports " +
                             topology.xrsec);
  }
  if (topology.name != "1P1G" &&
      config.theoretical_bandwidth_gbps <= 0.0) {
    throw std::runtime_error(
        "--theoretical-bw is required for 1P4G and 2x1P4G runs");
  }
  if (topology.name != "1P1G" && config.expected_xrsec == "any") {
    throw std::runtime_error(
        "--expected-xrsec on|off is required for 1P4G and 2x1P4G runs");
  }
  return topology;
}

}  // namespace ifoe

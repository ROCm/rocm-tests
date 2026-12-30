// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace cwsr {
constexpr int kSkip = 77;
struct Options {
  int gpu_count = 0;
  int duration_sec = 5;
  int iterations = 10;
  int queues_per_node = 8;
  int preempt_hz = 10;
  uint64_t seed = 1;
  bool qualify = false, allow_skip = false, apply_partition = false;
  bool restore_partition = false, allow_destructive = false;
  std::filesystem::path log_dir = "logs";
  std::filesystem::path report;
};
struct Node {
  int node_id = -1, num_xcc = 0, cu_count = 0, drm_minor = -1;
  uint64_t gpu_id = 0;
  int gfx = 0;
};
struct MqdImage {
  uint64_t gpu_id = 0, ctx_base = 0, stack_offset = 0, stack_size = 0;
  uint64_t save_start = 0, save_end = 0, restore_start = 0, restore_end = 0;
};
struct Check { std::string name; bool pass; std::string detail; };
Options parse_options(int argc, char** argv);
void print_help(const char* exe);
std::vector<Node> read_nodes();
std::string current_partition();
std::vector<MqdImage> parse_mqds(const std::string& text, int pid, uint64_t gpu_id);
std::string read_file(const std::filesystem::path& path);
void write_file(const std::filesystem::path& path, const std::string& text);
std::string shell_quote_json(const std::string& s);
int finish(const Options&, const std::string& test, const std::string& result,
           int code, const std::vector<Check>& checks,
           const std::vector<std::string>& blocked, bool print_summary = true);
bool run_workload(int device, int kind, uint64_t seed, int iterations,
                  double* elapsed_ms, uint64_t* checksum, std::string* error);
}

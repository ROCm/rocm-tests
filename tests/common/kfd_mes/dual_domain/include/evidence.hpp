// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "check.hpp"

#include <string>
#include <vector>

struct CommandResult {
  int status = -1;
  std::string output;
  std::string error;
  bool timed_out = false;
};

CommandResult run_command(const std::vector<std::string>& argv, int timeout_sec);

struct PartitionReport {
  std::vector<CheckResult> checks;
  bool dpx_ready = false;
};

PartitionReport collect_partition_evidence(int physical_gpus, int expected_cus_per_node);

struct DmesgReport {
  std::string text;
  std::vector<CheckResult> checks;
};

DmesgReport read_dmesg();

std::vector<CheckResult> evaluate_mes_dmesg(const std::string& full_log,
                                            const std::string& delta_log,
                                            int expected_gpus,
                                            int xcc_per_gpu,
                                            int expected_cus);

std::string dmesg_delta(const std::string& before, const std::string& after);

std::vector<CheckResult> evaluate_mes_firmware_log(int expected_gpus);

// Read while a cooperative queue is still resident on every DPX node.
// HQD instances are checked per KFD node. MES ring files are checked per physical GPU.
std::vector<CheckResult> evaluate_per_xcd_mes(int expected_nodes,
                                              int xcc_per_node,
                                              int physical_gpus);

struct ProcCheck {
  bool readable = false;
  std::string detail;
};

ProcCheck kfd_proc_state(int pid);

std::vector<CheckResult> evaluate_worker_artifacts(const std::string& log_dir,
                                                   int gpu_count,
                                                   int expected_cus);

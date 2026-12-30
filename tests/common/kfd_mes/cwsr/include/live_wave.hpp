// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once
#include "common.hpp"
#include <string>
#include <vector>

namespace cwsr {
enum class WaveKind { Spin, Straggler, Context };

struct CwsrHit {
  bool save = false, restore = false, stack = false;
  uint64_t previous_save = 0;
  uint64_t save_start = 0, save_end = 0, restore_start = 0, restore_end = 0;
  uint64_t stack_offset = 0, stack_size = 0;
};

// Resident kernels on ROCr queues. CU-mask toggles on those same queues are
// what produce MQD save/restore evidence on gfx1250. An idle queue does not.
class ResidentWaves {
 public:
  ResidentWaves();
  ~ResidentWaves();
  ResidentWaves(const ResidentWaves&) = delete;
  ResidentWaves& operator=(const ResidentWaves&) = delete;
  int add(int node_id, WaveKind kind = WaveKind::Spin, uint64_t seed = 1);
  void pulse(int index);
  void pulse_all();
  void stop();
  bool context_intact(int index) const;
  int node_id(int index) const;
  int size() const;

 private:
  struct Slot;
  struct Code;
  bool stopped_ = false;
  bool hsa_ready_ = false;
  std::vector<Slot*> slots_;
  std::vector<Code*> codes_;
};

CwsrHit fresh_cwsr(const std::string& before, const std::string& after, int pid, uint64_t gpu_id);
bool mqd_timestamps_equal(const std::string& before, const std::string& after, int pid, uint64_t gpu_id);
std::vector<std::string> kernel_log();
bool kernel_fault(const std::string& line);
std::string pass_mark(bool ok);
std::string hex_pair(uint64_t start, uint64_t end);
std::string seconds_text(double seconds);
void append_table(std::ostream& out, const std::vector<std::string>& headers,
                  const std::vector<std::vector<std::string>>& rows);
std::string frame_report(const std::string& body);
}

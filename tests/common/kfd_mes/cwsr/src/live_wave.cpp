// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "live_wave.hpp"
#include "spin_hsaco.hpp"
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <map>
#include <stdexcept>
#include <thread>
#include <vector>

namespace cwsr {
namespace {
void hsa_check(hsa_status_t status, const char* what) {
  if (status == HSA_STATUS_SUCCESS) return;
  const char* text = nullptr;
  hsa_status_string(status, &text);
  throw std::runtime_error(std::string(what) + " failed: " + (text ? text : std::to_string(status)));
}
struct QueueError { std::atomic<int> status{0}; };
void on_queue_error(hsa_status_t status, hsa_queue_t*, void* data) {
  static_cast<QueueError*>(data)->status.store(static_cast<int>(status));
}
struct PoolSearch { hsa_amd_memory_pool_t pool{}; bool found = false; };
hsa_status_t find_kernarg_pool(hsa_amd_memory_pool_t pool, void* data) {
  auto* search = static_cast<PoolSearch*>(data);
  hsa_amd_segment_t segment;
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &segment);
  if (segment != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
  uint32_t flags = 0;
  hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
  if ((flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT) &&
      (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED)) {
    search->pool = pool;
    search->found = true;
    return static_cast<hsa_status_t>(HSA_STATUS_INFO_BREAK);
  }
  return HSA_STATUS_SUCCESS;
}
hsa_status_t find_kernarg_agent(hsa_agent_t agent, void* data) {
  hsa_status_t status = hsa_amd_agent_iterate_memory_pools(agent, find_kernarg_pool, data);
  return status == static_cast<hsa_status_t>(HSA_STATUS_INFO_BREAK) ? status : HSA_STATUS_SUCCESS;
}
hsa_amd_memory_pool_t kernarg_pool() {
  PoolSearch search;
  hsa_iterate_agents(find_kernarg_agent, &search);
  if (!search.found) throw std::runtime_error("no fine-grained kernarg memory pool");
  return search.pool;
}
std::map<int, hsa_agent_t> gpu_agents() {
  struct Search { std::map<int, hsa_agent_t> agents; } search;
  auto visit = [](hsa_agent_t agent, void* data) -> hsa_status_t {
    auto* search = static_cast<Search*>(data);
    hsa_device_type_t type;
    hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type);
    if (type != HSA_DEVICE_TYPE_GPU) return HSA_STATUS_SUCCESS;
    uint32_t node = 0;
    hsa_agent_get_info(agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_DRIVER_NODE_ID), &node);
    search->agents.emplace(static_cast<int>(node), agent);
    return HSA_STATUS_SUCCESS;
  };
  hsa_iterate_agents(visit, &search);
  return search.agents;
}
const char* symbol_for(WaveKind kind) {
  if (kind == WaveKind::Straggler) return "cwsr_straggler.kd";
  if (kind == WaveKind::Context) return "cwsr_context_hold.kd";
  return "cwsr_resident_spin.kd";
}
}  // namespace

struct ResidentWaves::Code {
  hsa_agent_t agent{};
  WaveKind kind = WaveKind::Spin;
  hsa_code_object_reader_t reader{};
  hsa_executable_t executable{};
  uint64_t object = 0;
  uint32_t private_size = 0;
  uint32_t group_size = 0;
  bool reader_ok = false, executable_ok = false;
  ~Code() {
    if (executable_ok) hsa_executable_destroy(executable);
    if (reader_ok) hsa_code_object_reader_destroy(reader);
  }
  void load() {
    hsa_check(hsa_code_object_reader_create_from_memory(kSpinHsaco, kSpinHsacoSize, &reader),
              "hsa_code_object_reader_create_from_memory");
    reader_ok = true;
    hsa_check(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr,
                                        &executable),
              "hsa_executable_create_alt");
    executable_ok = true;
    hsa_check(hsa_executable_load_agent_code_object(executable, agent, reader, nullptr, nullptr),
              "hsa_executable_load_agent_code_object");
    hsa_check(hsa_executable_freeze(executable, nullptr), "hsa_executable_freeze");
    hsa_executable_symbol_t symbol;
    hsa_check(hsa_executable_get_symbol_by_name(executable, symbol_for(kind), &agent, &symbol),
              "hsa_executable_get_symbol_by_name");
    hsa_check(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &object),
              "kernel object");
    hsa_check(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE,
                                             &private_size),
              "private segment size");
    hsa_check(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE,
                                             &group_size),
              "group segment size");
  }
};

struct ResidentWaves::Slot {
  int node_id = -1;
  WaveKind kind = WaveKind::Spin;
  uint64_t seed = 1;
  hsa_agent_t agent{};
  hsa_queue_t* queue = nullptr;
  hsa_signal_t done{};
  bool signal_ok = false;
  void* raw = nullptr;
  uint32_t* running = nullptr;
  uint32_t* stop = nullptr;
  uint64_t* pre = nullptr;
  uint64_t* post = nullptr;
  QueueError error;
  Code* code = nullptr;
  std::vector<uint32_t> full, reduced;
  uint32_t bits = 0;
  bool reduced_on = false;
  bool joined = false;
  ~Slot() {
    if (signal_ok) hsa_signal_destroy(done);
    if (queue) hsa_queue_destroy(queue);
    if (raw) hsa_amd_memory_pool_free(raw);
  }
};

ResidentWaves::ResidentWaves() {
  hsa_check(hsa_init(), "hsa_init");
  hsa_ready_ = true;
}
ResidentWaves::~ResidentWaves() {
  try { stop(); } catch (...) {}
  for (auto* slot : slots_) delete slot;
  for (auto* code : codes_) delete code;
  if (hsa_ready_) hsa_shut_down();
}
int ResidentWaves::size() const { return static_cast<int>(slots_.size()); }
int ResidentWaves::node_id(int index) const { return slots_.at(index)->node_id; }

int ResidentWaves::add(int node_id, WaveKind kind, uint64_t seed) {
  if (stopped_) throw std::runtime_error("resident waves already stopped");
  auto agents = gpu_agents();
  auto found = agents.find(node_id);
  if (found == agents.end()) throw std::runtime_error("no HSA agent for KFD node " + std::to_string(node_id));
  Code* code = nullptr;
  for (auto* item : codes_)
    if (item->agent.handle == found->second.handle && item->kind == kind) code = item;
  if (!code) {
    code = new Code();
    code->agent = found->second;
    code->kind = kind;
    try { code->load(); } catch (...) { delete code; throw; }
    codes_.push_back(code);
  }
  auto* slot = new Slot();
  slots_.push_back(slot);
  slot->node_id = node_id;
  slot->kind = kind;
  slot->seed = seed;
  slot->agent = found->second;
  slot->code = code;
  auto pool = kernarg_pool();
  hsa_check(hsa_amd_memory_pool_allocate(pool, 8192, 0, &slot->raw), "hsa_amd_memory_pool_allocate");
  hsa_check(hsa_amd_agents_allow_access(1, &slot->agent, nullptr, slot->raw), "hsa_amd_agents_allow_access");
  std::memset(slot->raw, 0, 8192);
  auto* bytes = static_cast<unsigned char*>(slot->raw);
  slot->running = reinterpret_cast<uint32_t*>(bytes);
  slot->stop = slot->running + 1;
  slot->pre = reinterpret_cast<uint64_t*>(bytes + 512);
  slot->post = reinterpret_cast<uint64_t*>(bytes + 1024);
  auto* scratch = reinterpret_cast<uint32_t*>(bytes + 1536);
  for (int i = 0; i < 256; ++i) scratch[i] = static_cast<uint32_t>(i);
  void* kernarg = bytes + 256;
  if (kind == WaveKind::Straggler) {
    auto* args = static_cast<uint32_t**>(kernarg);
    args[0] = slot->running;
    args[1] = slot->stop;
    args[2] = scratch;
  } else if (kind == WaveKind::Context) {
    struct Args { uint32_t* running; uint32_t* stop; uint64_t* pre; uint64_t* post; uint64_t seed; };
    auto* args = static_cast<Args*>(kernarg);
    args->running = slot->running;
    args->stop = slot->stop;
    args->pre = slot->pre;
    args->post = slot->post;
    args->seed = seed;
  } else {
    auto* args = static_cast<uint32_t**>(kernarg);
    args[0] = slot->running;
    args[1] = slot->stop;
  }
  hsa_check(hsa_queue_create(slot->agent, 256, HSA_QUEUE_TYPE_MULTI, on_queue_error, &slot->error, UINT32_MAX,
                             UINT32_MAX, &slot->queue),
            "hsa_queue_create");
  hsa_check(hsa_signal_create(1, 0, nullptr, &slot->done), "hsa_signal_create");
  slot->signal_ok = true;
  uint32_t grid = kind == WaveKind::Straggler ? 1024u : 64u;
  uint32_t block = kind == WaveKind::Straggler ? 256u : 64u;
  uint64_t index = hsa_queue_add_write_index_screlease(slot->queue, 1);
  auto* packet = static_cast<hsa_kernel_dispatch_packet_t*>(slot->queue->base_address) +
                 (index & (slot->queue->size - 1));
  auto start = std::chrono::steady_clock::now();
  while ((packet->header & 0xff) != HSA_PACKET_TYPE_INVALID) {
    if (std::chrono::steady_clock::now() - start > std::chrono::seconds(2))
      throw std::runtime_error("AQL packet slot stayed occupied");
    std::this_thread::yield();
  }
  std::memset(packet, 0, sizeof(*packet));
  packet->setup = 1;
  packet->workgroup_size_x = block;
  packet->workgroup_size_y = 1;
  packet->workgroup_size_z = 1;
  packet->grid_size_x = grid;
  packet->grid_size_y = 1;
  packet->grid_size_z = 1;
  packet->private_segment_size = code->private_size;
  packet->group_segment_size = code->group_size;
  packet->kernel_object = code->object;
  packet->kernarg_address = kernarg;
  packet->completion_signal = slot->done;
  uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                    (1u << HSA_PACKET_HEADER_BARRIER) |
                    (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                    (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
  __atomic_store_n(&packet->header, header, __ATOMIC_RELEASE);
  hsa_signal_store_screlease(slot->queue->doorbell_signal, static_cast<hsa_signal_value_t>(index));
  start = std::chrono::steady_clock::now();
  while (__atomic_load_n(slot->running, __ATOMIC_ACQUIRE) == 0) {
    if (slot->error.status.load() != 0)
      throw std::runtime_error("queue reported HSA status " + std::to_string(slot->error.status.load()));
    if (std::chrono::steady_clock::now() - start > std::chrono::seconds(5))
      throw std::runtime_error("spin kernel did not become resident on node " + std::to_string(node_id));
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  uint32_t cu_count = 0;
  hsa_check(hsa_agent_get_info(slot->agent, static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT),
                               &cu_count),
            "compute unit count");
  slot->bits = std::max(32u, (cu_count + 31u) & ~31u);
  slot->full.assign((slot->bits + 31) / 32, 0xffffffffu);
  slot->reduced = slot->full;
  slot->reduced[0] &= ~0x3u;
  return static_cast<int>(slots_.size() - 1);
}

void ResidentWaves::pulse(int index) {
  auto* slot = slots_.at(index);
  if (slot->error.status.load() != 0)
    throw std::runtime_error("queue reported HSA status " + std::to_string(slot->error.status.load()));
  slot->reduced_on = !slot->reduced_on;
  const auto& mask = slot->reduced_on ? slot->reduced : slot->full;
  hsa_status_t status = hsa_amd_queue_cu_set_mask(slot->queue, slot->bits, mask.data());
  if (status != HSA_STATUS_SUCCESS && status != static_cast<hsa_status_t>(HSA_STATUS_CU_MASK_REDUCED))
    hsa_check(status, "hsa_amd_queue_cu_set_mask");
}
void ResidentWaves::pulse_all() { for (int i = 0; i < size(); ++i) pulse(i); }

void ResidentWaves::stop() {
  if (stopped_) return;
  stopped_ = true;
  for (auto* slot : slots_) __atomic_store_n(slot->stop, 1u, __ATOMIC_RELEASE);
  for (auto* slot : slots_) {
    if (slot->running && __atomic_load_n(slot->running, __ATOMIC_ACQUIRE))
      hsa_signal_wait_scacquire(slot->done, HSA_SIGNAL_CONDITION_LT, 1, 5000000000ull, HSA_WAIT_STATE_BLOCKED);
    slot->joined = true;
  }
}
bool ResidentWaves::context_intact(int index) const {
  const auto* slot = slots_.at(index);
  if (slot->kind != WaveKind::Context || !slot->joined) return false;
  for (int lane = 0; lane < 64; ++lane) {
    uint64_t expect = slot->seed + static_cast<uint64_t>(lane);
    if (slot->pre[lane] != expect || slot->post[lane] != expect) return false;
  }
  return true;
}

CwsrHit fresh_cwsr(const std::string& before, const std::string& after, int pid, uint64_t gpu_id) {
  CwsrHit hit;
  for (const auto& image : parse_mqds(before, pid, gpu_id))
    hit.previous_save = std::max(hit.previous_save, image.save_end);
  for (const auto& image : parse_mqds(after, pid, gpu_id)) {
    bool saved = image.save_start && image.save_end >= image.save_start && image.save_end > hit.previous_save;
    bool restored = image.restore_start && image.restore_end >= image.restore_start && image.restore_end >= image.save_end;
    if (!saved || !restored) continue;
    hit.save = hit.restore = true;
    hit.stack = image.stack_size && image.stack_offset < image.stack_size;
    hit.save_start = image.save_start;
    hit.save_end = image.save_end;
    hit.restore_start = image.restore_start;
    hit.restore_end = image.restore_end;
    hit.stack_offset = image.stack_offset;
    hit.stack_size = image.stack_size;
    if (hit.stack) break;
  }
  return hit;
}
bool mqd_timestamps_equal(const std::string& before, const std::string& after, int pid, uint64_t gpu_id) {
  auto stamps = [](const std::string& text, int pid, uint64_t gpu_id) {
    std::vector<std::array<uint64_t, 4>> out;
    for (const auto& image : parse_mqds(text, pid, gpu_id))
      out.push_back({image.save_start, image.save_end, image.restore_start, image.restore_end});
    std::sort(out.begin(), out.end());
    return out;
  };
  return stamps(before, pid, gpu_id) == stamps(after, pid, gpu_id);
}
std::vector<std::string> kernel_log() {
  std::vector<std::string> lines;
  FILE* pipe = popen("dmesg 2>/dev/null", "r");
  if (!pipe) return lines;
  char buffer[4096];
  while (fgets(buffer, sizeof(buffer), pipe)) lines.emplace_back(buffer);
  pclose(pipe);
  return lines;
}
std::string pass_mark(bool ok) { return ok ? "[PASS]" : "[FAIL]"; }

std::string hex_pair(uint64_t start, uint64_t end) {
  std::ostringstream out;
  out << "0x" << std::hex << start << "-0x" << end;
  return out.str();
}

std::string seconds_text(double seconds) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(2) << seconds << "s";
  return out.str();
}

void append_table(std::ostream& out, const std::vector<std::string>& headers,
                  const std::vector<std::vector<std::string>>& rows) {
  std::vector<size_t> widths(headers.size(), 0);
  for (size_t column = 0; column < headers.size(); ++column) widths[column] = headers[column].size();
  for (const auto& row : rows)
    for (size_t column = 0; column < row.size() && column < widths.size(); ++column)
      widths[column] = std::max(widths[column], row[column].size());
  auto rule = [&]() {
    out << "+";
    for (size_t width : widths) out << std::string(width + 2, '-') << "+";
    out << "\n";
  };
  auto line = [&](const std::vector<std::string>& cells) {
    out << "|";
    for (size_t column = 0; column < widths.size(); ++column) {
      const std::string text = column < cells.size() ? cells[column] : "";
      out << " " << text << std::string(widths[column] - std::min(widths[column], text.size()), ' ') << " |";
    }
    out << "\n";
  };
  rule();
  line(headers);
  rule();
  for (const auto& row : rows) line(row);
  rule();
}

std::string frame_report(const std::string& body) {
  size_t width = 80;
  for (size_t start = 0; start < body.size();) {
    size_t end = body.find('\n', start);
    if (end == std::string::npos) end = body.size();
    width = std::max(width, end - start);
    start = end + (end < body.size() ? 1 : 0);
  }
  const std::string bar(width, '=');
  const std::string dash(width, '-');
  std::ostringstream framed;
  std::istringstream lines(body);
  std::string line;
  bool first = true;
  bool header = true;
  while (std::getline(lines, line)) {
    if (first) {
      framed << bar << "\n" << line << "\n" << bar << "\n";
      first = false;
      continue;
    }
    if (header && line.empty()) {
      framed << dash << "\n";
      header = false;
      continue;
    }
    if (line.rfind("  OVERALL STATUS:", 0) == 0) framed << bar << "\n";
    framed << line << "\n";
  }
  framed << bar << "\n";
  return framed.str();
}

bool kernel_fault(const std::string& line) {
  static const char* patterns[] = {"MES failed", "Failed to evict", "ring gfx", "timeout",
                                   "GPU reset", "page fault", "hung", "amdgpu: failed"};
  if (line.find("amdgpu") == std::string::npos && line.find("kfd") == std::string::npos &&
      line.find("MES") == std::string::npos)
    return false;
  if (line.find("Corrected error") != std::string::npos || line.find("correctable") != std::string::npos)
    return false;
  for (const char* pattern : patterns)
    if (line.find(pattern) != std::string::npos) return true;
  return false;
}
}  // namespace cwsr

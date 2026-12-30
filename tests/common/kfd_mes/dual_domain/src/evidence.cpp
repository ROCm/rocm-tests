// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "evidence.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <poll.h>
#include <regex>
#include <set>
#include <sstream>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <signal.h>

namespace {

std::string to_lower_copy(std::string text) {
  for (char& ch : text) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return text;
}

std::string trim_copy(std::string text) {
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
    text.pop_back();
  }
  std::size_t start = 0;
  while (start < text.size() && std::isspace(static_cast<unsigned char>(text[start]))) {
    ++start;
  }
  return text.substr(start);
}

std::vector<std::string> split_lines(const std::string& text) {
  std::vector<std::string> lines;
  std::istringstream input(text);
  std::string line;
  while (std::getline(input, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    lines.push_back(line);
  }
  return lines;
}

bool contains_ci(const std::string& haystack, const std::string& needle) {
  return to_lower_copy(haystack).find(to_lower_copy(needle)) != std::string::npos;
}

std::string read_trimmed_file(const std::filesystem::path& path, std::string* error) {
  std::ifstream input(path);
  if (!input) {
    *error = "cannot read " + path.string() + ": " + std::strerror(errno);
    return {};
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return trim_copy(buffer.str());
}

std::vector<std::string> json_string_values(const std::string& text, const std::string& key) {
  std::vector<std::string> values;
  const std::string pattern = "\"" + key + "\"";
  std::size_t pos = 0;
  while ((pos = text.find(pattern, pos)) != std::string::npos) {
    const std::size_t colon = text.find(':', pos + pattern.size());
    if (colon == std::string::npos) {
      break;
    }
    const std::size_t open = text.find('"', colon + 1);
    if (open == std::string::npos) {
      break;
    }
    const std::size_t close = text.find('"', open + 1);
    if (close == std::string::npos) {
      break;
    }
    values.push_back(text.substr(open + 1, close - open - 1));
    pos = close + 1;
  }
  return values;
}

std::vector<long long> json_int_values(const std::string& text, const std::string& key) {
  std::vector<long long> values;
  const std::string pattern = "\"" + key + "\"";
  std::size_t pos = 0;
  while ((pos = text.find(pattern, pos)) != std::string::npos) {
    const std::size_t colon = text.find(':', pos + pattern.size());
    if (colon == std::string::npos) {
      break;
    }
    std::size_t number = colon + 1;
    while (number < text.size() && std::isspace(static_cast<unsigned char>(text[number]))) {
      ++number;
    }
    char* end = nullptr;
    const long long value = std::strtoll(text.c_str() + number, &end, 10);
    if (end == text.c_str() + number) {
      pos = number + 1;
      continue;
    }
    values.push_back(value);
    pos = static_cast<std::size_t>(end - text.c_str());
  }
  return values;
}

const std::vector<std::string>& mes_red_flags() {
  static const std::vector<std::string> flags = {
      "mes unrecoverable",     "ring test failed",        "remove_queue timeout",
      "unmap_queue timeout",   "doorbell allocation failed", "gpu reset",
      "ring timeout",          "mes init failed",         "failed to init mes",
      "hsa_status_error",      "opcode timeout",          "queue stall",
      "firmware assert",       "stuck packet"};
  return flags;
}

std::string first_red_flag(const std::string& text) {
  const std::string lower = to_lower_copy(text);
  for (const std::string& flag : mes_red_flags()) {
    if (lower.find(flag) != std::string::npos) {
      return flag;
    }
  }
  return {};
}

std::string bdf_of(const std::string& line) {
  static const std::regex bdf(R"(([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]))");
  std::smatch match;
  if (std::regex_search(line, match, bdf)) {
    return match[1].str();
  }
  return {};
}

}  // namespace

CommandResult run_command(const std::vector<std::string>& argv, int timeout_sec) {
  CommandResult result;
  if (argv.empty()) {
    result.error = "empty command";
    return result;
  }

  int out_pipe[2] = {-1, -1};
  int err_pipe[2] = {-1, -1};
  if (pipe(out_pipe) != 0 || pipe(err_pipe) != 0) {
    result.error = std::string("pipe failed: ") + std::strerror(errno);
    return result;
  }

  const pid_t pid = fork();
  if (pid < 0) {
    result.error = std::string("fork failed: ") + std::strerror(errno);
    close(out_pipe[0]);
    close(out_pipe[1]);
    close(err_pipe[0]);
    close(err_pipe[1]);
    return result;
  }
  if (pid == 0) {
    dup2(out_pipe[1], STDOUT_FILENO);
    dup2(err_pipe[1], STDERR_FILENO);
    close(out_pipe[0]);
    close(out_pipe[1]);
    close(err_pipe[0]);
    close(err_pipe[1]);
    std::vector<char*> c_argv;
    c_argv.reserve(argv.size() + 1);
    for (const std::string& arg : argv) {
      c_argv.push_back(const_cast<char*>(arg.c_str()));
    }
    c_argv.push_back(nullptr);
    execvp(c_argv[0], c_argv.data());
    _exit(127);
  }

  close(out_pipe[1]);
  close(err_pipe[1]);

  constexpr std::size_t kMaxBytes = 8 * 1024 * 1024;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
  bool out_open = true;
  bool err_open = true;
  while (out_open || err_open) {
    if (std::chrono::steady_clock::now() > deadline) {
      result.timed_out = true;
      kill(pid, SIGKILL);
      break;
    }
    pollfd fds[2] = {};
    nfds_t nfds = 0;
    int out_index = -1;
    int err_index = -1;
    if (out_open) {
      out_index = static_cast<int>(nfds);
      fds[nfds++] = pollfd{out_pipe[0], POLLIN, 0};
    }
    if (err_open) {
      err_index = static_cast<int>(nfds);
      fds[nfds++] = pollfd{err_pipe[0], POLLIN, 0};
    }
    const int poll_rc = poll(fds, nfds, 200);
    if (poll_rc < 0 && errno == EINTR) {
      continue;
    }
    auto drain = [&](int index, int fd, std::string* dest, bool* open_flag) {
      if (index < 0 || (fds[index].revents & (POLLIN | POLLHUP | POLLERR)) == 0) {
        return;
      }
      char buffer[4096];
      const ssize_t bytes = read(fd, buffer, sizeof(buffer));
      if (bytes > 0) {
        if (dest->size() < kMaxBytes) {
          const std::size_t room = kMaxBytes - dest->size();
          dest->append(buffer, buffer + std::min(room, static_cast<std::size_t>(bytes)));
        }
      } else {
        *open_flag = false;
      }
    };
    drain(out_index, out_pipe[0], &result.output, &out_open);
    drain(err_index, err_pipe[0], &result.error, &err_open);
  }
  close(out_pipe[0]);
  close(err_pipe[0]);

  int status = 0;
  if (waitpid(pid, &status, 0) < 0) {
    result.error += std::string(" waitpid failed: ") + std::strerror(errno);
    return result;
  }
  if (result.timed_out) {
    result.status = 124;
    result.error += " command timed out";
    return result;
  }
  if (WIFEXITED(status)) {
    result.status = WEXITSTATUS(status);
  } else if (WIFSIGNALED(status)) {
    result.status = 128 + WTERMSIG(status);
  }
  return result;
}

PartitionReport collect_partition_evidence(int physical_gpus, int expected_cus_per_node) {
  PartitionReport report;
  std::vector<std::string> sysfs_modes;
  std::string sysfs_error;
  for (const auto& entry : std::filesystem::directory_iterator("/sys/class/drm")) {
    const std::string name = entry.path().filename().string();
    if (name.rfind("card", 0) != 0) {
      continue;
    }
    const std::filesystem::path device = entry.path() / "device";
    std::string uevent_error;
    const std::string uevent = read_trimmed_file(device / "uevent", &uevent_error);
    if (uevent.find("DRIVER=amdgpu") == std::string::npos ||
        uevent.find("PCI_ID=") == std::string::npos) {
      continue;
    }
    std::string part_error;
    const std::string mode = read_trimmed_file(device / "current_compute_partition", &part_error);
    if (!part_error.empty()) {
      sysfs_error = part_error;
      continue;
    }
    sysfs_modes.push_back(mode);
  }
  std::sort(sysfs_modes.begin(), sysfs_modes.end());
  int sysfs_dpx = 0;
  int sysfs_other = 0;
  for (const std::string& mode : sysfs_modes) {
    if (mode == "DPX") {
      sysfs_dpx += 1;
    } else if (mode != "N/A") {
      sysfs_other += 1;
    }
  }
  const bool sysfs_ok = sysfs_error.empty() && sysfs_dpx == physical_gpus && sysfs_other == 0;
  std::ostringstream sysfs_detail;
  sysfs_detail << "physical GPUs " << physical_gpus << " DPX " << sysfs_dpx;
  for (const std::string& mode : sysfs_modes) {
    sysfs_detail << " " << mode;
  }
  if (!sysfs_error.empty()) {
    sysfs_detail << " error " << sysfs_error;
  }
  report.checks.push_back(
      {"DPX mode on physical GPU sysfs", sysfs_ok, sysfs_detail.str()});

  const CommandResult partition =
      run_command({"amd-smi", "static", "--partition", "--json"}, 60);
  const std::vector<std::string> modes =
      json_string_values(partition.output, "accelerator_partition");
  std::vector<std::string> active_modes;
  int unavailable_modes = 0;
  for (const std::string& mode : modes) {
    if (mode == "N/A") {
      unavailable_modes += 1;
    } else {
      active_modes.push_back(mode);
    }
  }
  const bool smi_partition_ok =
      partition.status == 0 && static_cast<int>(active_modes.size()) == physical_gpus &&
      std::all_of(active_modes.begin(), active_modes.end(),
                  [](const std::string& mode) { return mode == "DPX"; });
  std::ostringstream part_detail;
  part_detail << "amd-smi status " << partition.status << " accelerator_partition";
  for (const std::string& mode : active_modes) {
    part_detail << " " << mode;
  }
  part_detail << " na " << unavailable_modes;
  if (partition.status != 0) {
    part_detail << " stderr " << trim_copy(partition.error);
  }
  report.checks.push_back({"amd-smi accelerator partition is DPX", smi_partition_ok, part_detail.str()});

  const CommandResult asic = run_command({"amd-smi", "static", "--asic", "--json"}, 60);
  const std::vector<long long> cu_values = json_int_values(asic.output, "num_compute_units");
  const std::vector<std::string> gfx = json_string_values(asic.output, "target_graphics_version");
  const long long per_node = expected_cus_per_node;
  const long long per_gpu = per_node * 2;
  const bool per_partition = asic.status == 0 &&
                             static_cast<int>(cu_values.size()) == physical_gpus * 2 &&
                             std::all_of(cu_values.begin(), cu_values.end(),
                                         [&](long long cu) { return cu == per_node; });
  const bool per_die = asic.status == 0 && static_cast<int>(cu_values.size()) == physical_gpus &&
                       std::all_of(cu_values.begin(), cu_values.end(),
                                   [&](long long cu) { return cu == per_gpu; });
  const bool cu_ok = per_partition || per_die;
  std::ostringstream cu_detail;
  cu_detail << "num_compute_units";
  for (const long long cu : cu_values) {
    cu_detail << " " << cu;
  }
  if (!gfx.empty()) {
    cu_detail << " gfx " << gfx.front();
  }
  if (!cu_ok) {
    cu_detail << " expected " << per_node << " per partition or " << per_gpu << " per GPU";
  }
  report.checks.push_back(
      {"amd-smi CU count matches the DPX oracle", cu_ok, cu_detail.str()});

  const CommandResult temperature = run_command({"amd-smi", "metric", "--temperature"}, 60);
  std::vector<int> hotspots;
  for (const std::string& line : split_lines(temperature.output)) {
    const std::string lower = to_lower_copy(line);
    const std::size_t pos = lower.find("hotspot:");
    if (pos == std::string::npos) {
      continue;
    }
    const std::string rest = trim_copy(line.substr(pos + std::strlen("hotspot:")));
    if (contains_ci(rest, "n/a")) {
      continue;
    }
    char* end = nullptr;
    const long value = std::strtol(rest.c_str(), &end, 10);
    if (end != rest.c_str()) {
      hotspots.push_back(static_cast<int>(value));
    }
  }
  const bool thermal_ok =
      temperature.status == 0 && static_cast<int>(hotspots.size()) >= physical_gpus &&
      std::all_of(hotspots.begin(), hotspots.end(), [](int temp) { return temp > 0 && temp < 105; });
  std::ostringstream thermal_detail;
  thermal_detail << "hotspot_c";
  for (const int temp : hotspots) {
    thermal_detail << " " << temp;
  }
  report.checks.push_back(
      {"amd-smi reports every GPU present with a normal hotspot", thermal_ok, thermal_detail.str()});

  report.dpx_ready = sysfs_ok && smi_partition_ok;
  return report;
}

DmesgReport read_dmesg() {
  DmesgReport report;
  const CommandResult command = run_command({"dmesg", "-T"}, 60);
  report.text = command.output;
  if (command.status != 0 || command.timed_out) {
    report.checks.push_back(
        {"dmesg is readable", false,
         "status " + std::to_string(command.status) + " " + trim_copy(command.error)});
  } else {
    report.checks.push_back(
        {"dmesg is readable", true, "bytes " + std::to_string(command.output.size())});
  }
  return report;
}

std::string dmesg_delta(const std::string& before, const std::string& after) {
  std::unordered_map<std::string, int> remaining;
  for (const std::string& line : split_lines(before)) {
    remaining[line] += 1;
  }
  std::ostringstream delta;
  for (const std::string& line : split_lines(after)) {
    const auto it = remaining.find(line);
    if (it != remaining.end() && it->second > 0) {
      it->second -= 1;
      continue;
    }
    delta << line << "\n";
  }
  return delta.str();
}

std::string format_ids(const std::set<int>& ids) {
  std::ostringstream out;
  bool first = true;
  for (const int id : ids) {
    if (!first) {
      out << ",";
    }
    first = false;
    out << id;
  }
  return out.str();
}

std::vector<CheckResult> evaluate_mes_dmesg(const std::string& full_log,
                                            const std::string& delta_log,
                                            int expected_gpus,
                                            int xcc_per_gpu,
                                            int expected_cus) {
  std::vector<CheckResult> checks;
  const std::string boot_flag = first_red_flag(full_log);
  checks.push_back({"dmesg has no MES or KFD failure signature", boot_flag.empty(),
                    boot_flag.empty() ? "no red-flag strings in the current kernel log"
                                      : "found '" + boot_flag + "'"});

  const std::string delta_flag = first_red_flag(delta_log);
  checks.push_back({"workload dmesg delta is clean", delta_flag.empty(),
                    delta_flag.empty() ? "no new red-flag strings during the run"
                                       : "new '" + delta_flag + "'"});

  const std::regex init_re(
      R"(initializing instance[[:space:]]+([0-9]+)[[:space:]]+for xcd[[:space:]]+([0-9]+))",
      std::regex::icase);
  const std::regex ring_re(R"(instance[[:space:]]+([0-9]+)[[:space:]]+ring test passed)",
                           std::regex::icase);
  const std::regex dpx_re(
      R"(compute partition mode initialized:[[:space:]]*DPX[[:space:]]*\([[:space:]]*2[[:space:]]+nodes?,[[:space:]]*([0-9]+)[[:space:]]+cus)",
      std::regex::icase);

  struct GpuMes {
    std::set<int> initialized;
    std::set<int> ring_passed;
  };
  std::unordered_map<std::string, GpuMes> gpus;
  int unattributed_init = 0;
  int unattributed_ring = 0;
  std::vector<int> dpx_cus;
  std::set<int> expected_ids;
  for (int id = 0; id < xcc_per_gpu; ++id) {
    expected_ids.insert(id);
  }

  for (const std::string& line : split_lines(full_log)) {
    const std::string bdf = bdf_of(line);
    std::smatch match;
    if (std::regex_search(line, match, init_re)) {
      const int instance = std::stoi(match[1].str());
      const int xcd = std::stoi(match[2].str());
      if (bdf.empty() || instance != xcd) {
        unattributed_init += 1;
      } else {
        gpus[bdf].initialized.insert(instance);
      }
    }
    if (std::regex_search(line, match, ring_re)) {
      if (bdf.empty()) {
        unattributed_ring += 1;
      } else {
        gpus[bdf].ring_passed.insert(std::stoi(match[1].str()));
      }
    }
    if (std::regex_search(line, match, dpx_re)) {
      dpx_cus.push_back(std::stoi(match[1].str()));
    }
  }

  const bool xcc_known = xcc_per_gpu > 0;
  int ready_gpus = 0;
  std::ostringstream per_gpu;
  for (const auto& item : gpus) {
    const bool ready = xcc_known && item.second.initialized == expected_ids &&
                       item.second.ring_passed == expected_ids;
    if (ready) {
      ready_gpus += 1;
    }
    per_gpu << item.first << " init[" << format_ids(item.second.initialized) << "] ring["
            << format_ids(item.second.ring_passed) << "] ";
  }
  const bool instances_ok = xcc_known && static_cast<int>(gpus.size()) == expected_gpus &&
                            ready_gpus == expected_gpus && unattributed_init == 0 &&
                            unattributed_ring == 0 && boot_flag.empty();
  std::ostringstream init_detail;
  init_detail << "gpus " << gpus.size() << " expected " << expected_gpus << " xcc_per_gpu "
              << xcc_per_gpu << " unattributed_init " << unattributed_init << " unattributed_ring "
              << unattributed_ring << " " << per_gpu.str();
  if (instances_ok) {
    checks.push_back({"MES ring test passed once per XCD on every GPU", true, init_detail.str()});
  } else if (!gpus.empty() || unattributed_init != 0 || unattributed_ring != 0) {
    checks.push_back({"MES ring test passed once per XCD on every GPU", false, init_detail.str()});
  } else {
    checks.push_back(
        {"MES ring-test success line is absent from the live dmesg buffer", true,
         "no 'instance N ring test passed' line. This driver logs success at debug level as "
         "'ring test on <ring> succeeded', and that line is not in the default buffer. Per-XCD "
         "MES rings are checked from debugfs."});
  }

  const bool dpx_ok = static_cast<int>(dpx_cus.size()) >= expected_gpus &&
                      std::all_of(dpx_cus.begin(), dpx_cus.end(),
                                  [&](int cus) { return cus == expected_cus; });
  std::ostringstream dpx_detail;
  dpx_detail << "DPX (2 node) advertisements " << dpx_cus.size();
  for (const int cus : dpx_cus) {
    dpx_detail << " cus " << cus;
  }
  if (dpx_ok) {
    checks.push_back({"KFD advertises DPX as 2 nodes and the partition CU count", true, dpx_detail.str()});
  } else if (dpx_cus.empty()) {
    checks.push_back(
        {"DPX boot printk is absent from the live dmesg buffer", true,
         "no 'compute partition mode initialized: DPX' line. DPX and the CU count are checked "
         "through sysfs, amd-smi, and the KFD topology."});
  } else {
    dpx_detail << " expected " << expected_cus << " CUs";
    checks.push_back(
        {"KFD advertises DPX as 2 nodes and the partition CU count", false, dpx_detail.str()});
  }
  return checks;
}

bool mes_log_has_payload(const std::string& text) {
  std::string token;
  for (std::size_t i = 0; i <= text.size(); ++i) {
    const bool boundary = i == text.size() || std::isspace(static_cast<unsigned char>(text[i]));
    if (!boundary) {
      token.push_back(text[i]);
      continue;
    }
    if (token.empty()) {
      continue;
    }
    if (token.back() == ':') {
      token.clear();
      continue;
    }
    const bool nonzero = std::any_of(token.begin(), token.end(), [](unsigned char ch) {
      return ch != '0';
    });
    if (nonzero) {
      return true;
    }
    token.clear();
  }
  return false;
}

namespace {

std::string read_limited(const std::filesystem::path& path, std::size_t max_bytes, std::string* error) {
  std::ifstream input(path, std::ios::binary);
  if (!input) {
    *error = std::strerror(errno);
    return {};
  }
  std::string text;
  text.reserve(std::min(max_bytes, static_cast<std::size_t>(65536)));
  char buffer[8192];
  while (text.size() < max_bytes) {
    const std::size_t want = std::min(sizeof(buffer), max_bytes - text.size());
    input.read(buffer, static_cast<std::streamsize>(want));
    const auto got = input.gcount();
    if (got > 0) {
      text.append(buffer, static_cast<std::size_t>(got));
    }
    if (got <= 0) {
      break;
    }
  }
  return text;
}

bool instance_set_complete(const std::set<int>& instances, int xcc_per_gpu) {
  if (static_cast<int>(instances.size()) != xcc_per_gpu) {
    return false;
  }
  for (int instance = 0; instance < xcc_per_gpu; ++instance) {
    if (instances.count(instance) == 0) {
      return false;
    }
  }
  return true;
}

// /sys/kernel/debug/kfd/hqds numbers HQD instances globally across every XCD on the physical
// GPU, not per DPX node starting at 0. On a 2-node, 3-XCD-per-node DPX split the first node
// legitimately owns global instances {0,1,2} and the second owns {3,4,5}. A node's HQD
// coverage is therefore "complete" when its instances form any contiguous block of the
// right size, not specifically the block starting at 0.
bool contiguous_block_complete(const std::set<int>& instances, int block_size) {
  if (static_cast<int>(instances.size()) != block_size || instances.empty()) {
    return instances.empty() && block_size == 0;
  }
  const int span = *instances.rbegin() - *instances.begin() + 1;
  return span == block_size;
}

}  // namespace

std::vector<CheckResult> evaluate_mes_firmware_log(int expected_gpus) {
  std::vector<CheckResult> checks;
  const std::filesystem::path root = "/sys/kernel/debug/dri";
  std::error_code ec;
  if (!std::filesystem::exists(root, ec) || ec) {
    const int saved = errno;
    checks.push_back({"MES firmware trace is readable", false,
                      std::string(root) + " unavailable: " +
                          (ec ? ec.message() : std::strerror(saved)) +
                          ". Mount debugfs and run with permission to read it."});
    return checks;
  }

  const std::regex bdf_dir(R"(^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$)");
  std::vector<std::filesystem::path> logs;
  int bdf_dirs_seen = 0;
  std::error_code iter_ec;
  for (const auto& entry : std::filesystem::directory_iterator(root, iter_ec)) {
    if (iter_ec) {
      break;
    }
    const std::string name = entry.path().filename().string();
    if (!std::regex_match(name, bdf_dir)) {
      continue;
    }
    bdf_dirs_seen += 1;
    // Each is_regular_file probe gets its own error_code. A missing candidate file is an
    // expected "try the next name" outcome, not a directory-read failure, so it must not
    // leak into iter_ec / the overall readability check below.
    std::error_code probe_ec;
    std::filesystem::path candidate = entry.path() / "amdgpu_mes_log";
    if (!std::filesystem::is_regular_file(candidate, probe_ec)) {
      probe_ec.clear();
      candidate = entry.path() / "amdgpu_mes_event_log";
    }
    if (std::filesystem::is_regular_file(candidate, probe_ec)) {
      logs.push_back(candidate);
    }
  }
  if (iter_ec) {
    checks.push_back({"MES firmware trace is readable", false, iter_ec.message()});
    return checks;
  }
  if (logs.empty()) {
    // Some driver builds expose no MES firmware trace file. That is a driver-build fact, not a
    // failure: per-XCD MES scheduling is checked through the MES ring files and KFD hqds.
    checks.push_back(
        {"MES firmware trace file is absent from this driver build", true,
         "checked " + std::to_string(bdf_dirs_seen) +
             " GPU debugfs dir(s); neither amdgpu_mes_log nor amdgpu_mes_event_log exists. "
             "Per-XCD MES scheduling is instead confirmed via amdgpu_ring_mes_* and KFD hqds/rls."});
    return checks;
  }
  const bool count_ok = static_cast<int>(logs.size()) >= expected_gpus;
  if (!count_ok) {
    checks.push_back({"MES firmware trace is readable", false,
                      "found " + std::to_string(logs.size()) +
                          " GPU logs (amdgpu_mes_log or amdgpu_mes_event_log), expected at least " +
                          std::to_string(expected_gpus)});
    return checks;
  }
  checks.push_back({"MES firmware trace is readable", true,
                    std::to_string(logs.size()) + " GPU logs"});

  int payload_logs = 0;
  std::string flag;
  std::ostringstream detail;
  for (const std::filesystem::path& path : logs) {
    std::string read_error;
    const std::string text = read_limited(path, 2 * 1024 * 1024, &read_error);
    if (!read_error.empty() && text.empty()) {
      checks.push_back({"MES firmware trace is readable", false,
                        "cannot read " + path.string() + ": " + read_error});
      return checks;
    }
    const bool payload = mes_log_has_payload(text);
    if (payload) {
      payload_logs += 1;
    }
    if (flag.empty()) {
      flag = first_red_flag(text);
    }
    detail << path.parent_path().filename().string() << "/" << path.filename().string() << " bytes "
           << text.size() << (payload ? " payload " : " empty ");
  }

  checks.push_back({"MES firmware trace has scheduling records", payload_logs >= expected_gpus,
                    detail.str()});
  checks.push_back({"MES firmware trace has no scheduler failure", flag.empty(),
                    flag.empty() ? "no opcode timeout, stall, or firmware assert in the trace tail"
                                 : "found '" + flag + "'"});
  return checks;
}

std::vector<CheckResult> evaluate_per_xcd_mes(int expected_nodes, int xcc_per_node, int physical_gpus) {
  std::vector<CheckResult> checks;
  if (expected_nodes <= 0 || xcc_per_node <= 0 || physical_gpus <= 0) {
    checks.push_back({"Each DPX node has an HQD per XCD while the cooperative kernel is resident", false,
                      "node count, num_xcc, or physical GPU count is 0"});
    return checks;
  }

  // MES maps each DPX node's per-XCD queues through the same physical hardware, so the
  // second-spawned worker's queues can still be mid-creation for a brief window right when
  // its ready file first appears. Poll the debugfs snapshot for a few seconds instead of
  // taking a single immediate read, so a transient ordering delay isn't reported as a
  // missing HQD instance.
  bool hqd_ok = false;
  std::string hqd_detail;
  std::string hqds;
  const auto hqd_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (true) {
    std::string hqds_error;
    hqds = read_limited("/sys/kernel/debug/kfd/hqds", 8 * 1024 * 1024, &hqds_error);
    if (hqds.empty()) {
      hqd_ok = false;
      hqd_detail = hqds_error.empty() ? "/sys/kernel/debug/kfd/hqds is empty"
                                      : "cannot read /sys/kernel/debug/kfd/hqds: " + hqds_error;
    } else {
      std::map<int, std::set<int>> by_node;
      int current = -1;
      const std::regex node_re(R"(Node[[:space:]]+([0-9]+),)");
      const std::regex inst_re(R"(Inst[[:space:]]+([0-9]+),)");
      std::istringstream lines(hqds);
      std::string line;
      while (std::getline(lines, line)) {
        std::smatch match;
        if (std::regex_search(line, match, node_re)) {
          current = std::stoi(match[1].str());
          by_node[current];
        } else if (current >= 0 && std::regex_search(line, match, inst_re)) {
          by_node[current].insert(std::stoi(match[1].str()));
        }
      }
      int complete = 0;
      std::ostringstream detail;
      for (const auto& entry : by_node) {
        if (contiguous_block_complete(entry.second, xcc_per_node)) {
          complete += 1;
          detail << "node " << entry.first << " inst " << *entry.second.begin() << ".."
                 << *entry.second.rbegin() << " ";
        }
      }
      hqd_ok = complete == expected_nodes;
      if (!hqd_ok) {
        detail << "complete_nodes " << complete << " expected " << expected_nodes << " xcc_per_node "
               << xcc_per_node;
      }
      hqd_detail = detail.str();
    }
    if (hqd_ok || std::chrono::steady_clock::now() >= hqd_deadline) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }
  checks.push_back(
      {"Each DPX node has an HQD per XCD while the cooperative kernel is resident", hqd_ok, hqd_detail});

  const std::filesystem::path root = "/sys/kernel/debug/dri";
  std::error_code ec;
  if (!std::filesystem::exists(root, ec) || ec) {
    checks.push_back({"Each XCD has a MES ring", false,
                      std::string(root) + " unavailable: " + (ec ? ec.message() : std::strerror(errno))});
  } else {
    const int rings_per_gpu = xcc_per_node * (expected_nodes / physical_gpus);
    const std::regex bdf_dir(R"(^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$)");
    const std::regex ring_re(R"(amdgpu_ring_mes_([0-9]+))");
    int complete_gpus = 0;
    std::ostringstream ring_detail;
    for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
      if (ec) {
        break;
      }
      const std::string name = entry.path().filename().string();
      if (!std::regex_match(name, bdf_dir)) {
        continue;
      }
      std::set<int> instances;
      std::error_code dir_ec;
      for (const auto& file : std::filesystem::directory_iterator(entry.path(), dir_ec)) {
        if (dir_ec) {
          break;
        }
        const std::string filename = file.path().filename().string();
        std::smatch match;
        if (std::regex_search(filename, match, ring_re)) {
          instances.insert(std::stoi(match[1].str()));
        }
      }
      if (instance_set_complete(instances, rings_per_gpu)) {
        complete_gpus += 1;
        ring_detail << name << " rings 0.." << (rings_per_gpu - 1) << " ";
      }
    }
    const bool rings_ok = !ec && complete_gpus >= physical_gpus;
    if (!rings_ok) {
      ring_detail << "complete_gpus " << complete_gpus << " expected " << physical_gpus;
      if (ec) {
        ring_detail << " " << ec.message();
      }
    }
    checks.push_back({"Each XCD has a MES ring", rings_ok, ring_detail.str()});
  }

  return checks;
}

ProcCheck kfd_proc_state(int pid) {
  ProcCheck state;
  const std::filesystem::path path =
      std::filesystem::path("/sys/kernel/debug/kfd/proc") / std::to_string(pid);
  std::error_code ec;
  const bool exists = std::filesystem::exists(path, ec);
  if (ec) {
    state.readable = false;
    state.detail = ec.message();
    return state;
  }
  state.readable = true;
  state.detail = exists ? "present" : "absent";
  return state;
}

std::vector<CheckResult> evaluate_worker_artifacts(const std::string& log_dir,
                                                   int gpu_count,
                                                   int expected_cus) {
  std::vector<CheckResult> checks;
  for (int gpu = 0; gpu < gpu_count; ++gpu) {
    const std::filesystem::path result_path =
        std::filesystem::path(log_dir) / ("gpu" + std::to_string(gpu) + ".result");
    std::ifstream input(result_path);
    std::unordered_map<std::string, std::string> fields;
    std::string line;
    while (std::getline(input, line)) {
      const std::size_t eq = line.find('=');
      if (eq == std::string::npos) {
        continue;
      }
      fields[line.substr(0, eq)] = trim_copy(line.substr(eq + 1));
    }
    const bool present = input.good() || !fields.empty();
    auto field = [&](const std::string& key) -> std::string {
      const auto it = fields.find(key);
      return it == fields.end() ? "" : it->second;
    };
    const std::string error = field("error");
    bool numbers_ok = false;
    double gflops = 0;
    double bandwidth = 0;
    int iterations = 0;
    int cus = 0;
    int verify_errors = 1;
    int device_count = 0;
    int domain_sync = 0;
    int domain_blocks = 0;
    try {
      gflops = std::stod(field("gemm_gflops"));
      bandwidth = std::stod(field("bandwidth_gbs"));
      iterations = std::stoi(field("iterations"));
      cus = std::stoi(field("multiprocessor_count"));
      verify_errors = std::stoi(field("verification_errors"));
      device_count = std::stoi(field("device_count"));
      domain_sync = std::stoi(field("domain_sync"));
      domain_blocks = std::stoi(field("domain_blocks"));
      numbers_ok = true;
    } catch (const std::exception&) {
      numbers_ok = false;
    }
    const bool pass = present && numbers_ok && error.empty() && field("ok") == "1" &&
                      device_count == 1 && cus == expected_cus && domain_sync == 1 &&
                      domain_blocks == expected_cus && iterations > 0 && verify_errors == 0 &&
                      gflops >= 1.0 && bandwidth >= 10.0;
    std::ostringstream detail;
    detail << "device_count " << field("device_count") << " cus " << field("multiprocessor_count")
           << " domain_sync " << field("domain_sync") << " domain_blocks " << field("domain_blocks")
           << " iterations " << field("iterations") << " gflops " << field("gemm_gflops")
           << " bandwidth_gbs " << field("bandwidth_gbs") << " verification_errors "
           << field("verification_errors") << " streams " << field("streams");
    if (!error.empty()) {
      detail << " error " << error;
    }
    if (!present) {
      detail << " missing " << result_path.string();
    }
    checks.push_back(
        {"Partition " + std::to_string(gpu) + " dispatch completed", pass, detail.str()});
  }
  return checks;
}

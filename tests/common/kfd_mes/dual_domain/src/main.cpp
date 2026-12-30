// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "evidence.hpp"
#include "topology.hpp"
#include "worker.hpp"

#include <chrono>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <spawn.h>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern char** environ;

namespace {

constexpr int kSkipCode = 77;
constexpr int kDefaultDurationSec = 60;
constexpr int kDefaultHoldSec = 45;
constexpr int kDefaultGpuCount = 4;
constexpr int kPartitionsPerGpu = 2;
// CUs per XCC. The expected CUs on a DPX node are num_xcc x this value unless --cus-per-node is given.
constexpr int kDefaultCusPerXcc = 32;
constexpr int kBoardCusSmall = 96;   // 3 XCCs per DPX node (6-XCC, 192-CU die)
constexpr int kBoardCusLarge = 128;  // 4 XCDs per DPX node (8-XCD, 256-CU die)

struct Options {
  bool worker = false;
  bool help = false;
  int duration_sec = kDefaultDurationSec;
  int hold_sec = kDefaultHoldSec;
  int gpu_count = kDefaultGpuCount;
  int cus_per_node = 0;  // 0: derive from num_xcc x cus_per_xcc
  int cus_per_xcc = kDefaultCusPerXcc;
  std::string log_dir = "logs";
};

void print_usage(std::ostream& out) {
  out << "kfd_mes_dpx_8node_dual_domain_isolation\n"
      << "DPX 1P4G dual-domain isolation. Four GPUs, two nodes each.\n\n"
      << "Options:\n"
      << "  --duration-sec N     Per-partition stress duration in seconds (default " << kDefaultDurationSec
      << ", qualification 1800)\n"
      << "  --hold-sec N         Seconds to keep the cooperative kernel resident (default "
      << kDefaultHoldSec << ")\n"
      << "  --gpu-count N        Physical GPUs expected (default " << kDefaultGpuCount
      << "). KFD nodes expected are gpu-count x " << kPartitionsPerGpu << ".\n"
      << "  --cus-per-node N     CUs expected on each DPX node (default " << kDefaultCusPerNode
      << ")\n"
      << "  --log-dir PATH       Directory for per-partition logs and topology snapshots\n"
      << "  --apply-partition    Ask amd-smi to set DPX on each physical GPU before the run\n"
      << "  --help               Show this help\n";
}

int parse_positive(const std::string& text, const std::string& flag, int max_value) {
  char* end = nullptr;
  const long value = std::strtol(text.c_str(), &end, 10);
  if (end == text.c_str() || *end != '\0' || value <= 0 || value > max_value) {
    throw std::runtime_error(flag + " must be an integer from 1 to " + std::to_string(max_value));
  }
  return static_cast<int>(value);
}

bool safe_log_dir(const std::string& log_dir) {
  if (log_dir.empty() || log_dir.find('\n') != std::string::npos) {
    return false;
  }
  const std::filesystem::path path(log_dir);
  for (const auto& part : path) {
    if (part == "..") {
      return false;
    }
  }
  return true;
}

Options parse_options(int argc, char** argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need = [&](const std::string& flag) {
      if (i + 1 >= argc) {
        throw std::runtime_error(flag + " requires a value");
      }
      return std::string(argv[++i]);
    };
    if (arg == "--worker") {
      options.worker = true;
    } else if (arg == "--help" || arg == "-h") {
      options.help = true;
    } else if (arg == "--duration-sec") {
      options.duration_sec = parse_positive(need(arg), arg, 24 * 3600);
    } else if (arg == "--hold-sec") {
      options.hold_sec = parse_positive(need(arg), arg, 600);
    } else if (arg == "--gpu-count") {
      options.gpu_count = parse_positive(need(arg), arg, 16);
    } else if (arg == "--cus-per-node") {
      options.cus_per_node = parse_positive(need(arg), arg, 1024);
    } else if (arg == "--cus-per-xcc") {
      options.cus_per_xcc = parse_positive(need(arg), arg, 256);
    } else if (arg == "--log-dir") {
      options.log_dir = need(arg);
    } else if (arg == "--gpu-index" || arg == "--result" || arg == "--ready") {
      if (i + 1 >= argc) {
        throw std::runtime_error(arg + " requires a value");
      }
      ++i;
    } else {
      throw std::runtime_error("unknown argument " + arg);
    }
  }
  return options;
}

std::string executable_path() {
  char buffer[4096];
  const ssize_t length = readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
  if (length <= 0) {
    throw std::runtime_error("cannot resolve /proc/self/exe");
  }
  buffer[length] = '\0';
  return buffer;
}

void write_text(const std::filesystem::path& path, const std::string& text) {
  std::ofstream output(path);
  if (!output) {
    throw std::runtime_error("cannot write " + path.string());
  }
  output << text;
}

void append_checks(std::vector<CheckResult>* dest, const std::vector<CheckResult>& extra) {
  dest->insert(dest->end(), extra.begin(), extra.end());
}

struct Child {
  int gpu = -1;
  pid_t pid = -1;
  int status = -1;
  bool reaped = false;
};

bool spawn_worker(const Options& options, const std::string& exe, int gpu, Child* child) {
  const std::filesystem::path dir(options.log_dir);
  const std::string log_path = (dir / ("gpu" + std::to_string(gpu) + ".log")).string();
  const std::string result_path = (dir / ("gpu" + std::to_string(gpu) + ".result")).string();
  const std::string ready_path = (dir / ("gpu" + std::to_string(gpu) + ".ready")).string();
  std::filesystem::remove(ready_path);

  std::vector<std::string> arg_store = {
      exe,
      "--worker",
      "--gpu-index",
      std::to_string(gpu),
      "--duration-sec",
      std::to_string(options.duration_sec),
      "--hold-sec",
      std::to_string(options.hold_sec),
      "--cus-per-node",
      std::to_string(options.cus_per_node),
      "--log-dir",
      options.log_dir,
      "--result",
      result_path,
      "--ready",
      ready_path,
  };
  std::vector<char*> argv;
  for (std::string& arg : arg_store) {
    argv.push_back(arg.data());
  }
  argv.push_back(nullptr);

  std::vector<std::string> env_store;
  bool replaced = false;
  for (char** env = environ; env != nullptr && *env != nullptr; ++env) {
    std::string item(*env);
    if (item.rfind("HIP_VISIBLE_DEVICES=", 0) == 0) {
      item = "HIP_VISIBLE_DEVICES=" + std::to_string(gpu);
      replaced = true;
    }
    env_store.push_back(std::move(item));
  }
  if (!replaced) {
    env_store.push_back("HIP_VISIBLE_DEVICES=" + std::to_string(gpu));
  }
  std::vector<char*> envp;
  for (std::string& item : env_store) {
    envp.push_back(item.data());
  }
  envp.push_back(nullptr);

  posix_spawn_file_actions_t actions;
  posix_spawnattr_t attr;
  posix_spawn_file_actions_init(&actions);
  posix_spawnattr_init(&attr);
  posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, log_path.c_str(),
                                   O_WRONLY | O_CREAT | O_TRUNC, 0644);
  posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO, STDERR_FILENO);
  posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP);
  posix_spawnattr_setpgroup(&attr, 0);

  pid_t pid = -1;
  const int rc = posix_spawn(&pid, exe.c_str(), &actions, &attr, argv.data(), envp.data());
  posix_spawn_file_actions_destroy(&actions);
  posix_spawnattr_destroy(&attr);
  if (rc != 0) {
    std::cerr << "[FAIL] spawn gpu " << gpu << " failed: " << std::strerror(rc) << std::endl;
    return false;
  }
  child->gpu = gpu;
  child->pid = pid;
  std::cout << "[INFO] started gpu " << gpu << " pid " << pid << " HIP_VISIBLE_DEVICES=" << gpu
            << std::endl;
  return true;
}

bool wait_for_ready(const Options& options, int node_count, int timeout_sec) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
  auto next_report = std::chrono::steady_clock::now();
  std::cout << "[INFO] waiting up to " << timeout_sec << "s for " << node_count
            << " cooperative-hold ready files" << std::endl;
  while (std::chrono::steady_clock::now() < deadline) {
    std::vector<int> missing;
    for (int node = 0; node < node_count; ++node) {
      const auto path =
          std::filesystem::path(options.log_dir) / ("gpu" + std::to_string(node) + ".ready");
      if (!std::filesystem::exists(path)) {
        missing.push_back(node);
      }
    }
    if (missing.empty()) {
      std::cout << "[INFO] all " << node_count << " workers are in the cooperative hold" << std::endl;
      return true;
    }
    if (std::chrono::steady_clock::now() >= next_report) {
      std::ostringstream pending;
      for (std::size_t index = 0; index < missing.size(); ++index) {
        pending << (index == 0 ? "" : ",") << missing[index];
      }
      std::cout << "[INFO] ready " << (node_count - static_cast<int>(missing.size())) << "/"
                << node_count << " still waiting for gpu " << pending.str() << std::endl;
      next_report = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
  }
  std::cout << "[INFO] timed out waiting for cooperative-hold ready files" << std::endl;
  return false;
}

void reap_children(std::vector<Child>* children, int timeout_sec) {
  for (Child& child : *children) {
    if (child.pid < 0) {
      child.reaped = true;
    }
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
  while (true) {
    bool pending = false;
    for (const Child& child : *children) {
      if (!child.reaped) {
        pending = true;
      }
    }
    if (!pending) {
      return;
    }
    if (std::chrono::steady_clock::now() > deadline) {
      for (Child& child : *children) {
        if (!child.reaped) {
          kill(-child.pid, SIGKILL);
        }
      }
    }
    int status = 0;
    const pid_t pid = waitpid(-1, &status, WNOHANG);
    if (pid <= 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
      continue;
    }
    for (Child& child : *children) {
      if (child.pid == pid) {
        child.reaped = true;
        if (WIFEXITED(status)) {
          child.status = WEXITSTATUS(status);
        } else if (WIFSIGNALED(status)) {
          child.status = 128 + WTERMSIG(status);
        }
      }
    }
  }
}

int orchestrate(Options options) {
  std::cout << "test kfd_mes_dpx_8node_dual_domain_isolation\n";
  std::vector<CheckResult> checks;

  TopologySnapshot initial;
  std::string topology_error;
  const TopologyReadStatus initial_status = read_topology(&initial, &topology_error);
  if (initial_status == TopologyReadStatus::NotPresent) {
    std::cout << "KFD topology sysfs is not present (" << topology_error << "). Skipping.\n";
    return kSkipCode;
  }
  if (initial_status != TopologyReadStatus::Ok) {
    std::cerr << "[FAIL] " << topology_error << std::endl;
    return 1;
  }

  // Each DPX node holds half of the die's XCCs. The documented boards are 3 XCCs (96 CUs) and
  // 4 XCDs (128 CUs) per node. A derived value outside that set fails instead of weakening the CU checks.
  if (options.cus_per_node == 0) {
    const int xcc = initial.compute_nodes.empty() ? 0 : static_cast<int>(initial.compute_nodes.front().num_xcc);
    options.cus_per_node = xcc * options.cus_per_xcc;
    const bool supported = options.cus_per_node == kBoardCusSmall || options.cus_per_node == kBoardCusLarge;
    checks.push_back({"CU oracle derived from num_xcc is a documented board value", supported,
                      "num_xcc " + std::to_string(xcc) + " x " + std::to_string(options.cus_per_xcc) + " = " +
                          std::to_string(options.cus_per_node) + ", expected " + std::to_string(kBoardCusSmall) +
                          " or " + std::to_string(kBoardCusLarge)});
  } else {
    checks.push_back({"CU oracle derived from num_xcc is a documented board value", true,
                      "explicit --cus-per-node " + std::to_string(options.cus_per_node)});
  }

  TopologySnapshot before;
  if (read_topology(&before, &topology_error) != TopologyReadStatus::Ok) {
    checks.push_back({"KFD topology readable before the run", false, topology_error});
  } else {
    checks.push_back({"KFD topology readable before the run", true,
                      std::to_string(before.compute_nodes.size()) + " compute nodes"});
    append_checks(&checks, validate_topology(before, options.gpu_count * kPartitionsPerGpu,
                                             options.cus_per_node));
    append_checks(&checks, validate_dpx_pairs(before, options.gpu_count));
  }

  const PartitionReport partition =
      collect_partition_evidence(options.gpu_count, options.cus_per_node);
  append_checks(&checks, partition.checks);

  std::filesystem::create_directories(options.log_dir);
  if (read_topology(&before, &topology_error) == TopologyReadStatus::Ok) {
    write_text(std::filesystem::path(options.log_dir) / "topology_before.txt", format_topology(before));
  }

  const int node_count = options.gpu_count * kPartitionsPerGpu;
  const bool topology_count_ok = static_cast<int>(before.compute_nodes.size()) == node_count;
  // A CU-count mismatch still dispatches, so the log shows whether each domain accepts work.
  // The wrong node count or a non-DPX mode does not.
  const bool launch_workers = topology_count_ok && partition.dpx_ready;

  DmesgReport dmesg_before = read_dmesg();
  append_checks(&checks, dmesg_before.checks);
  if (dmesg_before.checks.empty() || dmesg_before.checks.front().passed) {
    write_text(std::filesystem::path(options.log_dir) / "dmesg_before.txt", dmesg_before.text);
  }

  std::vector<Child> children;
  int spawned = 0;
  if (launch_workers) {
    const std::string exe = executable_path();
    children.resize(static_cast<std::size_t>(node_count));
    for (int gpu = 0; gpu < node_count; ++gpu) {
      if (!spawn_worker(options, exe, gpu, &children[static_cast<std::size_t>(gpu)])) {
        checks.push_back({"Worker processes started", false, "posix_spawn failed"});
        break;
      }
      spawned += 1;
    }
    if (spawned == node_count) {
      checks.push_back({"Worker processes started", true,
                        std::to_string(spawned) + " workers"});
    }
  } else {
    checks.push_back({"Worker processes started", false,
                      "skipped because DPX topology was not ready for dual-domain dispatch"});
  }

  if (spawned == node_count) {
    const bool ready = wait_for_ready(options, node_count, 180);
    checks.push_back({"Cooperative kernel is resident on every GPU", ready,
                      ready ? "ready files written before the hold window"
                            : "timed out waiting for ready files"});
    if (ready) {
      bool queues_visible = true;
      std::ostringstream queue_detail;
      bool debugfs_ok = true;
      for (const Child& child : children) {
        const ProcCheck state = kfd_proc_state(static_cast<int>(child.pid));
        queue_detail << "pid " << child.pid << " " << state.detail << " ";
        if (!state.readable) {
          debugfs_ok = false;
          queues_visible = false;
        } else if (state.detail != "present") {
          queues_visible = false;
        }
      }
      if (!debugfs_ok) {
        checks.push_back({"KFD process table shows active workers", false,
                          "debugfs is not readable. " + queue_detail.str()});
      } else {
        checks.push_back({"KFD process table shows active workers", queues_visible, queue_detail.str()});
      }
      const int xcc_per_gpu = before.compute_nodes.empty()
                                  ? 0
                                  : static_cast<int>(before.compute_nodes.front().num_xcc);
      append_checks(&checks, evaluate_per_xcd_mes(node_count, xcc_per_gpu, options.gpu_count));
    }
    reap_children(&children, options.duration_sec + options.hold_sec + 240);
    bool exits_ok = true;
    std::ostringstream exit_detail;
    for (const Child& child : children) {
      exit_detail << "gpu" << child.gpu << " pid " << child.pid << " status " << child.status << " ";
      if (!child.reaped || child.status != 0) {
        exits_ok = false;
      }
    }
    checks.push_back({"Worker exit status is 0", exits_ok, exit_detail.str()});
    append_checks(&checks, evaluate_worker_artifacts(options.log_dir, node_count, options.cus_per_node));

    bool teardown_ok = true;
    bool teardown_readable = true;
    std::ostringstream teardown_detail;
    const auto teardown_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < teardown_deadline) {
      teardown_ok = true;
      teardown_readable = true;
      teardown_detail.str("");
      for (const Child& child : children) {
        const ProcCheck state = kfd_proc_state(static_cast<int>(child.pid));
        teardown_detail << "pid " << child.pid << " " << state.detail << " ";
        if (!state.readable) {
          teardown_readable = false;
          teardown_ok = false;
        } else if (state.detail != "absent") {
          teardown_ok = false;
        }
      }
      if (!teardown_readable || teardown_ok) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    checks.push_back({"KFD process table is empty after worker exit", teardown_ok,
                      teardown_readable ? teardown_detail.str()
                                        : "debugfs is not readable. " + teardown_detail.str()});
  } else if (spawned > 0) {
    reap_children(&children, 30);
    checks.push_back({"Worker processes started", false,
                      "spawned " + std::to_string(spawned) + " of " +
                          std::to_string(node_count)});
  }

  TopologySnapshot after;
  if (read_topology(&after, &topology_error) != TopologyReadStatus::Ok) {
    checks.push_back({"KFD topology readable after the run", false, topology_error});
  } else {
    write_text(std::filesystem::path(options.log_dir) / "topology_after.txt", format_topology(after));
    append_checks(&checks, validate_topology(after, node_count, options.cus_per_node));
    append_checks(&checks, validate_dpx_pairs(after, options.gpu_count));
    if (!before.compute_nodes.empty()) {
      append_checks(&checks, compare_topology(before, after));
    }
  }

  DmesgReport dmesg_after = read_dmesg();
  if (!dmesg_after.checks.empty() && dmesg_after.checks.front().passed) {
    write_text(std::filesystem::path(options.log_dir) / "dmesg_after.txt", dmesg_after.text);
    const std::string delta = dmesg_delta(dmesg_before.text, dmesg_after.text);
    write_text(std::filesystem::path(options.log_dir) / "dmesg_delta.txt", delta);
    const TopologySnapshot& xcc_source = !after.compute_nodes.empty() ? after : before;
    const int xcc_per_gpu =
        xcc_source.compute_nodes.empty() ? 0 : static_cast<int>(xcc_source.compute_nodes.front().num_xcc);
    append_checks(&checks, evaluate_mes_dmesg(dmesg_after.text, delta, options.gpu_count, xcc_per_gpu,
                                              options.cus_per_node));
  } else {
    append_checks(&checks, dmesg_after.checks);
  }
  append_checks(&checks, evaluate_mes_firmware_log(options.gpu_count));

  bool passed = true;
  std::ostringstream summary;
  for (const CheckResult& check : checks) {
    const char* tag = check.passed ? "[PASS] " : "[FAIL] ";
    std::cout << tag << check.name << ": " << check.detail << std::endl;
    summary << tag << check.name << ": " << check.detail << "\n";
    if (!check.passed) {
      passed = false;
    }
  }
  std::cout << "RESULT: " << (passed ? "PASS" : "FAIL") << std::endl;
  summary << "RESULT: " << (passed ? "PASS" : "FAIL") << "\n";
  write_text(std::filesystem::path(options.log_dir) / "summary.txt", summary.str());
  return passed ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    bool worker = false;
    for (int i = 1; i < argc; ++i) {
      if (std::string(argv[i]) == "--worker") {
        worker = true;
      }
    }
    if (worker) {
      return run_worker(argc, argv);
    }
    const Options options = parse_options(argc, argv);
    if (options.help) {
      print_usage(std::cout);
      return 0;
    }
    if (!safe_log_dir(options.log_dir)) {
      std::cerr << "[FAIL] log directory is empty or contains '..'\n";
      return 1;
    }
    return orchestrate(options);
  } catch (const std::exception& ex) {
    std::cerr << "[FAIL] " << ex.what() << std::endl;
    return 1;
  }
}

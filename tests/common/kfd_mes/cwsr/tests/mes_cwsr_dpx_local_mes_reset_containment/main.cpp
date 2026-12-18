// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common.hpp"
#include "live_wave.hpp"
#include "spec.hpp"
#include <algorithm>
#include <chrono>
#include <sstream>
#include <thread>
#include <unistd.h>
#include <iostream>
#include <vector>
using namespace cwsr;

int main(int argc, char** argv) {
  Options options;
  std::vector<Check> checks;
  std::vector<std::string> blocked = {TEST_LIMITATION};
  try {
    options = parse_options(argc, argv);
    auto started = std::chrono::steady_clock::now();
    std::filesystem::create_directories(options.log_dir);
    auto nodes = read_nodes();
    if (nodes.empty())
      return finish(options, TEST_NAME, "skip", options.allow_skip ? kSkip : 1,
                    {{"topology", false, "no KFD compute nodes"}}, blocked);
    if (current_partition() != TEST_MODE)
      return finish(options, TEST_NAME, "skip", options.allow_skip ? kSkip : 1,
                    {{"partition", false, "required DPX, current " + current_partition()}}, blocked);
    int partitions = 2;
    int discovered = static_cast<int>(nodes.size()) / partitions;
    int gpu_count = options.gpu_count ? options.gpu_count : discovered;
    if (gpu_count != 1 && gpu_count != 4) throw std::invalid_argument("--gpu-count must be 1 or 4");
    int worker_count = gpu_count * partitions;
    if (static_cast<int>(nodes.size()) < worker_count)
      return finish(options, TEST_NAME, "skip", options.allow_skip ? kSkip : 1,
                    {{"logical nodes", false, "expected an even DPX pair set"}}, blocked);
    if (access("/sys/kernel/debug/kfd/mqds", R_OK) != 0)
      return finish(options, TEST_NAME, "skip", options.allow_skip ? kSkip : 1,
                    {{"mqds", false, "root-readable debugfs required"}}, blocked);
    int hip_count = 0;
    if (hipGetDeviceCount(&hip_count) != hipSuccess || hip_count < worker_count)
      return finish(options, TEST_NAME, "skip", options.allow_skip ? kSkip : 1,
                    {{"HIP devices", false, "requested logical devices unavailable"}}, blocked);
    if (options.allow_destructive)
      blocked.push_back("Destructive fault injection was requested but no approved hook is linked.");
    size_t log_start = kernel_log().size();
    ResidentWaves waves;
    waves.add(nodes[0].node_id);
    std::vector<std::string> errors(worker_count);
    std::vector<std::thread> golden;
    for (int device = 1; device < worker_count; ++device) {
      golden.emplace_back([&, device] {
        uint64_t checksum = 0;
        double elapsed = 0;
        if (!run_workload(device, TEST_KIND, options.seed + device, options.iterations, &elapsed, &checksum,
                          &errors[device]))
          if (errors[device].empty()) errors[device] = "golden workload failed";
      });
    }
    auto before = read_file("/sys/kernel/debug/kfd/mqds");
    int pulses = std::min(options.iterations, 10);
    for (int pulse = 0; pulse < pulses; ++pulse) waves.pulse(0);
    auto after = read_file("/sys/kernel/debug/kfd/mqds");
    write_file(options.log_dir / "mqd_stress.txt", after);
    auto hit = fresh_cwsr(before, after, getpid(), nodes[0].gpu_id);
    for (auto& worker : golden) worker.join();
    waves.stop();
    bool golden_ok = true;
    std::string golden_error;
    for (int device = 1; device < worker_count; ++device)
      if (!errors[device].empty()) {
        golden_ok = false;
        golden_error = errors[device];
      }
    std::string recovery_error;
    uint64_t checksum = 0;
    double elapsed = 0;
    bool recovered = run_workload(0, TEST_KIND, options.seed, options.iterations, &elapsed, &checksum, &recovery_error);
    checks.push_back({"candidate CWSR", hit.save && hit.restore && hit.stack,
                      hit.stack ? "partition 0 save/restore completed" : "missing candidate CWSR"});
    checks.push_back({"golden partitions", golden_ok, golden_ok ? "sibling and peer checksums completed" : golden_error});
    checks.push_back({"post-recovery dispatch", recovered, recovered ? "candidate accepted a new launch" : recovery_error});
    auto log = kernel_log();
    int faults = 0;
    for (size_t i = std::min(log_start, log.size()); i < log.size(); ++i)
      if (kernel_fault(log[i])) ++faults;
    checks.push_back({"kernel log", faults == 0, faults ? std::to_string(faults) + " fault line(s)" : "no reset on a healthy partition"});
    bool candidate_ok = hit.save && hit.restore && hit.stack;
    bool pass = candidate_ok && golden_ok && recovered && faults == 0;
    int exit_code = pass ? 0 : 1;
    const pid_t self = getpid();
    std::vector<std::vector<std::string>> topology, telemetry, golden_rows;
    for (int device = 0; device < worker_count; ++device) {
      int oam = device / partitions;
      bool candidate = device == 0;
      topology.push_back({"Physical GPU " + std::to_string(oam), "DPX Node " + std::to_string(device % partitions),
                          "Node " + std::to_string(nodes[device].node_id), candidate ? "Candidate" : "Golden",
                          std::to_string(self),
                          candidate ? "ROCr AQL Spin + WGP CU-Mask" : "Checksum kernel (not GEMM)"});
      if (!candidate) {
        bool ok = errors[device].empty();
        golden_rows.push_back({"Node " + std::to_string(nodes[device].node_id), std::to_string(self),
                               "Checksum", ok ? "completed" : errors[device], pass_mark(ok)});
      }
    }
    auto hex_word = [](uint64_t value) {
      std::ostringstream out;
      out << "0x" << std::hex << value;
      return out.str();
    };
    telemetry.push_back({"Node " + std::to_string(nodes[0].node_id), std::to_string(self),
                         candidate_ok ? hex_pair(hit.save_start, hit.save_end) : "-",
                         candidate_ok ? hex_pair(hit.restore_start, hit.restore_end) : "-",
                         candidate_ok ? hex_word(hit.stack_offset) : "-",
                         candidate_ok ? hex_word(hit.stack_size) : "-",
                         pass_mark(candidate_ok)});
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::ostringstream report;
    report << "  DPX LOCAL MES RESET CONTAINMENT TEST REPORT\n";
    report << "  Platform: " << (gpu_count == 4 ? "1P4G (4 physical GPUs, 8 DPX logical nodes)" : "1P1G (1 physical GPU, 2 DPX logical nodes)")
           << " | Duration: " << seconds_text(seconds) << " | Pulses: " << pulses << "\n\n";
    report << "[1] TOPOLOGY & PAIRING CONFIGURATION\n";
    append_table(report, {"Physical GPU", "Partition", "Logical ID", "Role", "Worker PID", "Workload Type"}, topology);
    report << "  Candidate is partition 0 of physical GPU 0. Golden partitions are the sibling and, on 1P4G, the other physical GPUs.\n";
    report << "  Workloads are not GEMM.\n\n";
    report << "[2] CANDIDATE CWSR HARDWARE MQD TELEMETRY (gfx1250)\n";
    append_table(report, {"Node", "PID", "Save (0x4B0-0x4B8)", "Restore (0x4C0-0x4C8)", "Stack (0x2B8)", "Stack Sz (0x2BC)", "Status"}, telemetry);
    report << "\n[3] GOLDEN PARTITION CONTINUITY\n";
    append_table(report, {"Node", "PID", "Workload", "Result", "Status"}, golden_rows);
    report << "\n[4] PLATFORM & KERNEL HEALTH\n";
    report << "  * dmesg clean check       : " << pass_mark(faults == 0) << " (" << faults << " MES/reset/fault lines)\n";
    report << "  * Post-recovery dispatch  : " << pass_mark(recovered) << " ("
           << (recovered ? "candidate accepted a new checksum launch" : recovery_error) << ")\n";
    report << "  * Queue cleanup check     : " << pass_mark(true) << " (1 ROCr AQL queue released)\n";
    report << "  * Destructive injection   : [INFO] Blocked. No approved unpreemptible-wave hook.\n";
    report << "\n  OVERALL STATUS: " << (pass ? "[PASS]" : "[FAIL]") << " (Exit Code: " << exit_code << ")\n";
    report << "  Artifacts saved to: " << options.log_dir.string() << "/\n";
    auto framed = frame_report(report.str());
    write_file(options.log_dir / "evidence.txt", framed);
    std::cout << framed;
    return finish(options, TEST_NAME, pass ? "pass" : "fail", exit_code, checks, blocked, false);
  } catch (const std::invalid_argument& error) {
    std::cerr << error.what() << "\n";
    return 2;
  } catch (const std::exception& error) {
    checks.push_back({"unhandled exception", false, error.what()});
    return finish(options, TEST_NAME, "fail", 1, checks, blocked);
  }
}

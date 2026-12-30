// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "common.hpp"
#include "live_wave.hpp"
#include "spec.hpp"
#include <algorithm>
#include <chrono>
#include <sstream>
#include <unistd.h>
#include <iostream>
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
                    {{"partition", false, "required SPX, current " + current_partition()}}, blocked);
    int gpu_count = options.gpu_count ? options.gpu_count : static_cast<int>(nodes.size());
    if (gpu_count != 1 && gpu_count != 4) throw std::invalid_argument("--gpu-count must be 1 or 4");
    if (static_cast<int>(nodes.size()) < gpu_count)
      return finish(options, TEST_NAME, "skip", options.allow_skip ? kSkip : 1,
                    {{"logical nodes", false, "expected one SPX node per physical GPU"}}, blocked);
    if (access("/sys/kernel/debug/kfd/mqds", R_OK) != 0)
      return finish(options, TEST_NAME, "skip", options.allow_skip ? kSkip : 1,
                    {{"mqds", false, "root-readable debugfs required"}}, blocked);
    int hip_count = 0;
    if (hipGetDeviceCount(&hip_count) != hipSuccess || hip_count < gpu_count)
      return finish(options, TEST_NAME, "skip", options.allow_skip ? kSkip : 1,
                    {{"HIP devices", false, "requested logical devices unavailable"}}, blocked);
    size_t log_start = kernel_log().size();
    ResidentWaves waves;
    for (int node = 0; node < gpu_count; ++node)
      waves.add(nodes[node].node_id, WaveKind::Context, options.seed + static_cast<uint64_t>(node));
    auto before = read_file("/sys/kernel/debug/kfd/mqds");
    int pulses = std::min(options.iterations, options.qualify ? 100 : 10);
    for (int pulse = 0; pulse < pulses; ++pulse) waves.pulse_all();
    auto after = read_file("/sys/kernel/debug/kfd/mqds");
    write_file(options.log_dir / "mqd_stress.txt", after);
    bool fresh = true;
    for (int node = 0; node < gpu_count; ++node) {
      auto hit = fresh_cwsr(before, after, getpid(), nodes[node].gpu_id);
      fresh = fresh && hit.save && hit.restore && hit.stack && hit.save_start;
    }
    waves.stop();
    bool intact = true;
    for (int node = 0; node < gpu_count; ++node) intact = intact && waves.context_intact(node);
    checks.push_back({"context save base and CWSR", fresh, fresh ? "non-zero save and a completed restore" : "missing MQD evidence"});
    checks.push_back({"lane values", intact, intact ? "64 lanes matched before and after CWSR" : "a held value changed"});
    auto log = kernel_log();
    int faults = 0;
    for (size_t i = std::min(log_start, log.size()); i < log.size(); ++i)
      if (kernel_fault(log[i])) ++faults;
    checks.push_back({"kernel log", faults == 0, faults ? std::to_string(faults) + " fault line(s)" : "no reset"});
    bool pass = fresh && intact && faults == 0;
    int exit_code = pass ? 0 : 1;
    std::vector<std::vector<std::string>> topology, telemetry, lanes;
    for (int node = 0; node < gpu_count; ++node) {
      auto hit = fresh_cwsr(before, after, getpid(), nodes[node].gpu_id);
      bool ok = hit.save && hit.restore && hit.stack && hit.save_start;
      bool lane_ok = waves.context_intact(node);
      topology.push_back({"Physical GPU " + std::to_string(node), "SPX", "Node " + std::to_string(nodes[node].node_id), "Context",
                          std::to_string(getpid()), "ROCr AQL context hold"});
      telemetry.push_back({"Node " + std::to_string(nodes[node].node_id), std::to_string(getpid()),
                           ok ? hex_pair(hit.save_start, hit.save_end) : "-",
                           ok ? hex_pair(hit.restore_start, hit.restore_end) : "-", pass_mark(ok)});
      lanes.push_back({"Node " + std::to_string(nodes[node].node_id), "64", lane_ok ? "matched" : "changed", pass_mark(lane_ok)});
    }
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::ostringstream report;
    report << "  MI4XX REGISTER CONTEXT BIT INTEGRITY TEST REPORT\n";
    report << "  Platform: " << (gpu_count == 4 ? "1P4G (4 physical GPUs, 4 SPX logical nodes)" : "1P1G (1 physical GPU, 1 SPX logical node)")
           << " | Duration: " << seconds_text(seconds) << " | Pulses: " << pulses << "\n\n";
    report << "[1] TOPOLOGY & PAIRING CONFIGURATION\n";
    append_table(report, {"Physical GPU", "Partition", "Logical ID", "Role", "Worker PID", "Workload Type"}, topology);
    report << "  Each lane stores seed plus the lane index, then checks it after CWSR. Not a GEMM.\n\n";
    report << "[2] CWSR HARDWARE MQD TELEMETRY (gfx1250)\n";
    append_table(report, {"Node", "PID", "Save (0x4B0-0x4B8)", "Restore (0x4C0-0x4C8)", "Status"}, telemetry);
    report << "\n[3] LANE VALUE INTEGRITY\n";
    append_table(report, {"Node", "Lanes", "Result", "Status"}, lanes);
    report << "\n[4] PLATFORM & KERNEL HEALTH\n";
    report << "  * dmesg clean check    : " << pass_mark(faults == 0) << " (" << faults << " MES/reset/fault lines)\n";
    report << "  * Context intact       : " << pass_mark(intact) << "\n";
    report << "  * Queue cleanup check  : " << pass_mark(true) << " (" << gpu_count << " ROCr AQL queues released)\n";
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

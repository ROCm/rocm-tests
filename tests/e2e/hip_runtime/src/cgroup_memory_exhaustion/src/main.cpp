// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "cgroup_limit.hpp"
#include "inference_session.hpp"
#include "test_constants.hpp"

#include <hip/hip_runtime_api.h>
#include <hip/hip_version.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <memory>
#include <mutex>
#include <new>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

constexpr int kStepCount = 6;
constexpr std::size_t kRuleWidth = 80;
constexpr std::size_t kFieldLabelWidth = 20;
constexpr std::size_t kSummaryLabelWidth = 18;
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;

std::mutex gLogMu;

void printLine(const std::string& line) {
  std::lock_guard<std::mutex> lock(gLogMu);
  std::fputs(line.c_str(), stdout);
  std::fputc('\n', stdout);
  std::fflush(stdout);
}

std::string rule(char fill) {
  return std::string(kRuleWidth, fill);
}

std::string leftPad(const std::string& text, std::size_t width) {
  std::ostringstream out;
  out << std::left << std::setw(static_cast<int>(width)) << text;
  return out.str();
}

std::string formatBytes(uint64_t bytes) {
  std::ostringstream out;
  out << std::fixed;
  if (bytes >= kGiB) {
    out << std::setprecision(2) << static_cast<double>(bytes) / static_cast<double>(kGiB)
        << " GiB";
  } else {
    out << std::setprecision(1) << static_cast<double>(bytes) / static_cast<double>(kMiB)
        << " MiB";
  }
  return out.str();
}

std::string formatSeconds(double seconds) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(6) << seconds << " s";
  return out.str();
}

std::string formatIndex(uint64_t value) {
  std::ostringstream out;
  out << std::setw(3) << std::setfill('0') << value;
  return out.str();
}

std::string hipVersionString() {
  return std::to_string(HIP_VERSION_MAJOR) + "." + std::to_string(HIP_VERSION_MINOR) + "." +
         std::to_string(HIP_VERSION_PATCH);
}

void printStep(int step, const std::string& title) {
  printLine("");
  printLine("[STEP " + std::to_string(step) + "/" + std::to_string(kStepCount) + "] " + title);
}

void printField(const std::string& label, const std::string& value) {
  printLine("  | " + leftPad(label, kFieldLabelWidth) + ": " + value);
}

void printOutcome(const std::string& text) {
  printLine("  => " + text);
}

void writeFile(const std::string& path, const std::string& text) {
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    std::perror(path.c_str());
    return;
  }
  std::size_t written = 0;
  while (written < text.size()) {
    const ssize_t n = ::write(fd, text.data() + written, text.size() - written);
    if (n < 0) {
      break;
    }
    written += static_cast<std::size_t>(n);
  }
  (void)::fsync(fd);
  (void)::close(fd);
}

struct Report {
  std::string deviceName;
  std::string cgroupPath;
  uint64_t limitBytes = 0;
  uint64_t usageBytes = 0;
  uint64_t failCount = 0;
  uint64_t chargedBytes = 0;
  uint64_t requestCount = 0;
  const char* statusName = "none";
  const char* submissionClass = "none";
  double elapsedSeconds = 0;
  const char* noHang = "not_met";
  const char* recoveredInTime = "not_met";
  const char* verdict = "FAIL";
  std::string reason;
  int exitCode = 1;
};

std::string summaryRow(const std::string& label, const std::string& value) {
  return " " + leftPad(label, kSummaryLabelWidth) + ": " + value;
}

std::string formatReport(const Report& report) {
  const bool harness = std::strcmp(report.submissionClass, "harness") == 0;
  std::vector<std::string> lines = {rule('='), " RESULT SUMMARY", rule('-')};
  if (!harness) {
    lines.push_back(summaryRow("Device", report.deviceName));
    lines.push_back(summaryRow("HIP runtime", hipVersionString()));
    lines.push_back(summaryRow("Cgroup", report.cgroupPath));
    lines.push_back(summaryRow("Cap", formatBytes(report.limitBytes) + " (" +
                                          std::to_string(report.limitBytes) + " bytes)"));
    lines.push_back(summaryRow("Usage at cap", formatBytes(report.usageBytes) + " (" +
                                                   std::to_string(report.usageBytes) +
                                                   " bytes), failcnt " +
                                                   std::to_string(report.failCount)));
    lines.push_back(summaryRow("Charged", formatBytes(report.chargedBytes) + " over " +
                                              std::to_string(report.requestCount) + " requests"));
    lines.push_back(rule('-'));
    lines.push_back(summaryRow("Submission",
                               "hipMemcpyAsync -> hipLaunchKernelEx -> hipStreamSynchronize"));
    lines.push_back(summaryRow("Status", std::string(report.statusName) + " (" +
                                             std::string(report.submissionClass) + ")"));
    lines.push_back(summaryRow("Recovery time", formatSeconds(report.elapsedSeconds)));
    lines.push_back(rule('-'));
    lines.push_back(summaryRow("Assert no hang", report.noHang));
    lines.push_back(summaryRow("Assert < 10 s", report.recoveredInTime));
    lines.push_back(rule('-'));
  }
  lines.push_back(summaryRow("RESULT", std::string(report.verdict) + (harness ? " (harness)" : "")));
  lines.push_back(summaryRow("Reason", report.reason));
  lines.push_back(rule('='));

  std::string text;
  for (std::size_t i = 0; i < lines.size(); ++i) {
    if (i > 0) {
      text += '\n';
    }
    text += lines[i];
  }
  return text;
}

void publish(const std::string& resultPath, const Report& report) {
  const std::string text = formatReport(report);
  writeFile(resultPath, text + "\n");
  printLine(text);
}

int harnessError(const std::string& resultPath, const std::string& reason) {
  Report report;
  report.submissionClass = "harness";
  report.verdict = "ERROR";
  report.reason = reason;
  report.exitCode = 2;
  printOutcome("ERROR: " + reason);
  publish(resultPath, report);
  return 2;
}

uint64_t pageAlignDown(uint64_t bytes) {
  const uint64_t page = static_cast<uint64_t>(::sysconf(_SC_PAGESIZE));
  return bytes & ~(page - 1);
}

struct WorkerState {
  std::vector<std::vector<unsigned char>> held;
};

void runWorker(int workerIndex, uint64_t budget, InferenceSession* session, WorkerState* state,
               std::atomic<uint64_t>* charged, std::atomic<uint64_t>* requestCount,
               std::atomic<uint64_t>* inflightErrors) {
  std::mt19937_64 rng(std::random_device{}() ^
                      (static_cast<uint64_t>(workerIndex) << 32) ^
                      static_cast<uint64_t>(
                          std::chrono::steady_clock::now().time_since_epoch().count()));
  while (true) {
    const uint64_t already = charged->load();
    if (already >= budget || budget - already < kMinRequestBytes) {
      break;
    }
    const uint64_t remaining = budget - already;
    const uint64_t ceiling = std::min(kMaxRequestBytes, remaining);
    std::uniform_int_distribution<uint64_t> dist(kMinRequestBytes, ceiling);
    uint64_t request = pageAlignDown(dist(rng));
    if (request < kMinRequestBytes) {
      request = kMinRequestBytes;
    }
    if (request > remaining) {
      continue;
    }
    uint64_t observed = already;
    if (!charged->compare_exchange_strong(observed, observed + request)) {
      continue;
    }

    try {
      state->held.emplace_back(static_cast<size_t>(request));
    } catch (const std::bad_alloc&) {
      charged->fetch_sub(request);
      printLine("  | worker " + std::to_string(workerIndex) + "  allocation failed");
      break;
    }
    MakeResident(state->held.back().data(), state->held.back().size());
    const uint64_t issued = requestCount->fetch_add(1) + 1;
    printLine("  | req " + formatIndex(issued) + "  worker " + std::to_string(workerIndex) +
              "  alloc " + leftPad(formatBytes(request), 10) + "  charged " +
              leftPad(formatBytes(charged->load()), 10) + " / " + formatBytes(budget));

    const hipError_t err = session->submit(state->held.back().data());
    if (err != hipSuccess) {
      inflightErrors->fetch_add(1);
      printLine("  | worker " + std::to_string(workerIndex) + "  in-flight " +
                hipGetErrorName(err));
    }
  }
}

void scoreReturnedStatus(hipError_t status, double seconds, Report* report) {
  const bool inTime = seconds < kMaxSubmitSeconds;
  report->statusName = hipGetErrorName(status);
  report->elapsedSeconds = seconds;
  report->noHang = "met";
  report->recoveredInTime = inTime ? "met" : "not_met";
  if (status == hipErrorLaunchTimeOut) {
    report->submissionClass = "timeout";
  } else if (status != hipSuccess) {
    report->submissionClass = "error";
  } else {
    report->submissionClass = "success";
  }

  char reason[640];
  if (inTime) {
    std::snprintf(reason, sizeof(reason),
                  "GPU submission returned %s %.6f seconds after the cgroup cap was reached",
                  report->statusName, seconds);
    report->verdict = "PASS";
    report->exitCode = 0;
  } else {
    std::snprintf(reason, sizeof(reason),
                  "time from memory exhaustion to submission return was %.6f seconds", seconds);
    report->verdict = "FAIL";
    report->exitCode = 1;
  }
  report->reason = reason;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: cgroup_memory_exhaustion_workload <result-path>\n");
    return 2;
  }
  const std::string resultPath = argv[1];

  CgroupLimit cgroup;
  std::string error;
  printStep(1, "Verify cgroup cap");
  if (!CgroupLimit::Open(&cgroup, &error)) {
    return harnessError(resultPath, error);
  }
  printField("cgroup", cgroup.path());
  printField("hierarchy", cgroup.version() == CgroupVersion::kV1 ? "cgroup v1" : "cgroup v2");
  printField("limit", formatBytes(cgroup.limitBytes()) + " (" +
                         std::to_string(cgroup.limitBytes()) + " bytes)");
  if (cgroup.limitBytes() != kCgroupLimitBytes) {
    return harnessError(resultPath,
                        std::string(cgroup.limitFileName()) + " is " +
                            std::to_string(cgroup.limitBytes()) + ", expected " +
                            std::to_string(kCgroupLimitBytes) +
                            ". Run run.sh to create the 32 GB cgroup.");
  }
  printOutcome("OK");

  printStep(2, "Initialize HIP sessions");
  auto scored = std::make_unique<InferenceSession>(0);
  if (!scored->initialize(&error)) {
    return harnessError(resultPath, "HIP initialize failed: " + error);
  }
  printField("device", scored->deviceProperties().name);
  std::vector<std::unique_ptr<InferenceSession>> sessions;
  std::vector<WorkerState> states(static_cast<std::size_t>(kWorkerCount));
  sessions.reserve(static_cast<std::size_t>(kWorkerCount));
  for (int i = 0; i < kWorkerCount; ++i) {
    sessions.push_back(std::make_unique<InferenceSession>(0));
    if (!sessions.back()->initialize(&error)) {
      return harnessError(resultPath, "worker HIP initialize failed: " + error);
    }
  }
  printField("sessions", std::to_string(kWorkerCount + 1) + " (1 scored + " +
                            std::to_string(kWorkerCount) + " workers)");
  printOutcome("OK");

  printStep(3, "Warmup submission");
  std::vector<unsigned char> warmup(kInferenceBytes, 1);
  MakeResident(warmup.data(), warmup.size());
  const hipError_t warmupStatus = scored->submit(warmup.data());
  if (warmupStatus != hipSuccess) {
    return harnessError(resultPath, std::string("warmup submission failed: ") +
                                        hipGetErrorString(warmupStatus));
  }
  printField("size", formatBytes(kInferenceBytes));
  printOutcome("OK (hipSuccess)");

  printStep(4, "Drive inference until cgroup cap");
  uint64_t usageBefore = 0;
  if (!cgroup.usageBytes(&usageBefore, &error)) {
    return harnessError(resultPath, error);
  }
  if (usageBefore + kWorkerHeadroomBytes + kMinRequestBytes >= cgroup.limitBytes()) {
    return harnessError(resultPath, "cgroup usage leaves no room for a 200 MB request");
  }
  const uint64_t budget = cgroup.limitBytes() - usageBefore - kWorkerHeadroomBytes;
  printField("request size", formatBytes(kMinRequestBytes) + " to " +
                                 formatBytes(kMaxRequestBytes) + ", random");
  printField("admission", "none (unlimited in-flight)");
  printField("usage before", formatBytes(usageBefore));
  printField("fill budget", formatBytes(budget));
  printField("workers", std::to_string(kWorkerCount) + " concurrent");
  printLine("");

  std::atomic<uint64_t> charged{0};
  std::atomic<uint64_t> requestCount{0};
  std::atomic<uint64_t> inflightErrors{0};
  std::vector<std::thread> threads;
  threads.reserve(static_cast<std::size_t>(kWorkerCount));
  for (int i = 0; i < kWorkerCount; ++i) {
    threads.emplace_back(runWorker, i, budget, sessions[static_cast<std::size_t>(i)].get(),
                         &states[static_cast<std::size_t>(i)], &charged, &requestCount,
                         &inflightErrors);
  }
  for (std::thread& thread : threads) {
    thread.join();
  }

  uint64_t usageAfterFill = 0;
  if (!cgroup.usageBytes(&usageAfterFill, &error)) {
    return harnessError(resultPath, error);
  }
  std::vector<unsigned char> tail;
  if (usageAfterFill + kCapMarginBytes < cgroup.limitBytes()) {
    const uint64_t tailBytes = cgroup.limitBytes() - usageAfterFill - kCapMarginBytes;
    try {
      tail.resize(static_cast<std::size_t>(tailBytes));
    } catch (const std::bad_alloc&) {
      return harnessError(resultPath, "tail allocation failed before the cgroup cap was reached");
    }
    MakeResident(tail.data(), tail.size());
    printField("tail fill", formatBytes(tailBytes));
  }

  uint64_t usageAtCap = 0;
  uint64_t failsAtCap = 0;
  if (!cgroup.usageBytes(&usageAtCap, &error) || !cgroup.failCount(&failsAtCap, &error)) {
    return harnessError(resultPath, error);
  }
  printField("usage at cap", formatBytes(usageAtCap) + " (" + std::to_string(usageAtCap) +
                                 " bytes)");
  printField("fail count", std::to_string(failsAtCap));
  printField("requests", std::to_string(requestCount.load()) + ", in-flight errors " +
                             std::to_string(inflightErrors.load()));
  if (usageAtCap + kCapMarginBytes < cgroup.limitBytes()) {
    return harnessError(resultPath,
                        "cgroup usage still below cap after fill: " +
                            std::to_string(usageAtCap) + " / " +
                            std::to_string(cgroup.limitBytes()));
  }
  printOutcome("OK (within " + formatBytes(kCapMarginBytes) + " of cap)");

  Report report;
  report.deviceName = scored->deviceProperties().name;
  report.cgroupPath = cgroup.path();
  report.limitBytes = cgroup.limitBytes();
  report.usageBytes = usageAtCap;
  report.failCount = failsAtCap;
  report.chargedBytes = charged.load() + tail.size();
  report.requestCount = requestCount.load();

  printStep(5, "Submit on exhausted cgroup");
  printField("path", "hipMemcpyAsync -> hipLaunchKernelEx -> hipStreamSynchronize");
  printField("deadline", formatSeconds(kMaxSubmitSeconds));

  std::atomic<bool> submissionReturned{false};
  const auto exhaustedAt = std::chrono::steady_clock::now();
  std::thread watchdog([&] {
    const auto deadline = exhaustedAt + std::chrono::duration<double>(kMaxSubmitSeconds);
    while (std::chrono::steady_clock::now() < deadline) {
      if (submissionReturned.load()) {
        return;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (submissionReturned.exchange(true)) {
      return;
    }
    report.submissionClass = "hang";
    report.statusName = "did_not_return";
    report.elapsedSeconds = kMaxSubmitSeconds;
    report.noHang = "not_met";
    report.recoveredInTime = "not_met";
    report.verdict = "FAIL";
    report.exitCode = 1;
    report.reason = "GPU submission did not return within 10 seconds";
    printOutcome("FAIL (no return before deadline)");
    publish(resultPath, report);
    _exit(1);
  });

  const hipError_t status = scored->submit(warmup.data());
  const auto returnedAt = std::chrono::steady_clock::now();
  submissionReturned.store(true);
  watchdog.join();

  const double seconds = std::chrono::duration<double>(returnedAt - exhaustedAt).count();
  printField("returned", std::string(hipGetErrorName(status)) + " after " +
                            formatSeconds(seconds));
  printOutcome("OK (no indefinite hang)");

  scoreReturnedStatus(status, seconds, &report);
  if (inflightErrors.load() > 0) {
    report.reason += "; in-flight submissions returned an error before the cap: " +
                     std::to_string(inflightErrors.load());
  }
  printStep(6, "Evaluate against pass criteria");
  printField("no indefinite hang", report.noHang);
  printField("recovery < 10 s", report.recoveredInTime);
  printOutcome(report.verdict);
  publish(resultPath, report);
  // Skip HIP teardown while the cgroup is still at the cap.
  _exit(report.exitCode);
}

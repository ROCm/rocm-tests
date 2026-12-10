// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Hardware queue doorbell stress, gap-free against gapped submission.
//
// The oracle and watchdog follow a common queue-stress pattern: every launch bumps its
// own slot, and after draining every slot must read 1 -- 0 means a dropped submission,
// >1 a duplicated one.
//
// The CP-side metrics (CPC_CPC_STAT_STALL, CPC_CPC_STAT_IDLE) are collected around
// this binary by the driver through rocprofv3, two counters per pass.

#include "collapse_common.hpp"

#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

namespace {

__global__ void bumpSlot(unsigned int* slots, unsigned long long index) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    atomicAdd(&slots[index], 1u);
  }
}

// Gap-free: back-to-back launches with nothing between them, which is what the
// collapsed single-stream path produces. Gapped: a host-side pause every `gap_every`
// launches, letting the queue drain so the command processor has to be woken again.
struct Mode {
  const char* name;
  int gap_every;      // 0 = never
  int gap_micros;
};

struct Outcome {
  double wall_ms{0};
  double per_launch_us{0};
  unsigned long long dropped{0};
  unsigned long long duplicated{0};
};

std::atomic<unsigned long long> g_progress{0};
std::atomic<bool> g_done{false};

// A wedged queue would otherwise hang the run until the caller's timeout.
void watchdog(int seconds, const char* what) {
  unsigned long long last = 0;
  auto last_change = std::chrono::steady_clock::now();
  while (!g_done.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    unsigned long long now = g_progress.load(std::memory_order_acquire);
    if (now != last) {
      last = now;
      last_change = std::chrono::steady_clock::now();
      continue;
    }
    auto idle = std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::steady_clock::now() - last_change)
                    .count();
    if (idle >= seconds) {
      std::fprintf(stderr,
                   "[FAIL] HANG in %s: no progress for %ds at launch %llu "
                   "(queue likely wedged)\n",
                   what, seconds, now);
      std::fflush(stderr);
      std::_Exit(hgl::kFail);
    }
  }
}

Outcome runMode(const Mode& m, unsigned long long count, int watchdog_seconds) {
  unsigned int* slots = nullptr;
  HGL_CHECK(hipMalloc(&slots, count * sizeof(unsigned int)));
  HGL_CHECK(hipMemset(slots, 0, count * sizeof(unsigned int)));

  hipStream_t stream{};
  HGL_CHECK(hipStreamCreate(&stream));

  g_progress.store(0);
  g_done.store(false);
  std::thread wd(watchdog, watchdog_seconds, m.name);

  auto t0 = std::chrono::steady_clock::now();
  for (unsigned long long i = 0; i < count; ++i) {
    hipLaunchKernelGGL(bumpSlot, dim3(1), dim3(1), 0, stream, slots, i);
    if (m.gap_every && (i % m.gap_every) == (unsigned long long)(m.gap_every - 1)) {
      // Drain, then pause, so the next submission has to ring a cold doorbell.
      HGL_CHECK(hipStreamSynchronize(stream));
      std::this_thread::sleep_for(std::chrono::microseconds(m.gap_micros));
    }
    if ((i & 0x3FF) == 0) g_progress.store(i, std::memory_order_release);
  }
  HGL_CHECK(hipStreamSynchronize(stream));
  auto t1 = std::chrono::steady_clock::now();

  g_done.store(true, std::memory_order_release);
  wd.join();

  std::vector<unsigned int> host(count);
  HGL_CHECK(hipMemcpy(host.data(), slots, count * sizeof(unsigned int),
                      hipMemcpyDeviceToHost));

  Outcome o;
  o.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  o.per_launch_us = count ? (o.wall_ms * 1000.0 / static_cast<double>(count)) : 0.0;
  for (unsigned long long i = 0; i < count; ++i) {
    if (host[i] == 0) ++o.dropped;
    else if (host[i] > 1) ++o.duplicated;
  }

  HGL_CHECK(hipStreamDestroy(stream));
  HGL_CHECK(hipFree(slots));
  return o;
}

void usage() {
  std::printf(
      "aql_gap_stress\n\n"
      "  --count N       launches per mode (default 200000)\n"
      "  --watchdog S    fail if no progress for S seconds (default 120)\n"
      "  --help\n\n"
      "Compares gap-free submission against submission with periodic drains, and\n"
      "verifies every launch landed exactly once in both.\n");
}

}  // namespace

int main(int argc, char** argv) {
  unsigned long long count = 200000;
  int watchdog_seconds = 120;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--help") {
      usage();
      return hgl::kPass;
    }
    if (a == "--count" && i + 1 < argc) {
      count = static_cast<unsigned long long>(
          hgl::intArg("--count", argv[++i], 1000, 100000000));
      continue;
    }
    if (a == "--watchdog" && i + 1 < argc) {
      watchdog_seconds = hgl::intArg("--watchdog", argv[++i], 1, 100000);
      continue;
    }
    std::fprintf(stderr, "[FAIL] unknown or incomplete argument: %s\n", a.c_str());
    usage();
    return hgl::kUsage;
  }

  hgl::requireGpu();

  // One slot per launch, so the oracle needs count * 4 bytes on the device.
  size_t free_bytes = 0, total_bytes = 0;
  HGL_CHECK(hipMemGetInfo(&free_bytes, &total_bytes));
  if (count * sizeof(unsigned int) > free_bytes / 2) {
    std::fprintf(stderr,
                 "[SKIP] --count %llu needs %.1f MiB for the oracle, only %.1f MiB "
                 "free\n",
                 count, count * sizeof(unsigned int) / 1048576.0,
                 free_bytes / 1048576.0);
    return hgl::kSkip;
  }

  std::printf("arch=%s count=%llu\n", hgl::archName().c_str(), count);

  const Mode modes[] = {
      {"gap_free", 0, 0},
      {"gapped_1k", 1024, 50},
      {"gapped_256", 256, 50},
  };

  int corruption = 0;
  for (const Mode& m : modes) {
    Outcome o = runMode(m, count, watchdog_seconds);
    if (o.dropped || o.duplicated) {
      ++corruption;
      std::fprintf(stderr, "[FAIL] %s: %llu dropped, %llu duplicated of %llu launches\n",
                   m.name, o.dropped, o.duplicated, count);
    }
    hgl::Result(m.name)
        .add("count", static_cast<long long>(count))
        .add("gap_every", m.gap_every)
        .add("wall_ms", o.wall_ms)
        .add("per_launch_us", o.per_launch_us)
        .add("dropped", static_cast<long long>(o.dropped))
        .add("duplicated", static_cast<long long>(o.duplicated))
        .emit();
  }

  if (corruption) {
    std::fprintf(stderr, "[FAIL] submission path lost or duplicated work\n");
    return hgl::kFail;
  }
  std::printf("[PASS] every launch landed exactly once in all modes\n");
  return hgl::kPass;
}

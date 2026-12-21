// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// CPU cost of blocking waits: do waits sleep on a KFD interrupt event, or spin?
//   event_wait_bench [iters=20] [kernel_ms=50] [idle_s=0] [sched=blocking|event|auto]
// Prints "EVWAIT wall_s=<x> cpu_s=<y> cpu_pct=<z> wait_thread_cpu_pct=<w>" over the measured waits (cpu: the whole
// process; wait_thread: only the thread that waits), then
// "IDLE ..." for an idle_s sleep with no GPU work outstanding.
#include <hip/hip_runtime.h>
#include <sys/resource.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { \
  std::fprintf(stderr, "%s failed: %s\n", #x, hipGetErrorString(e)); std::exit(1); } } while (0)

__global__ void spin_ticks(long long ticks) {
  long long t0 = wall_clock64();
  while (wall_clock64() - t0 < ticks) {}
}

static double cpu_seconds(int who = RUSAGE_SELF) {
  rusage ru{};
  getrusage(who, &ru);
  return ru.ru_utime.tv_sec + ru.ru_stime.tv_sec + 1e-6 * (ru.ru_utime.tv_usec + ru.ru_stime.tv_usec);
}

int main(int argc, char** argv) {
  int iters = argc > 1 ? std::atoi(argv[1]) : 20;
  long long ns = (argc > 2 ? std::atoll(argv[2]) : 50) * 1000000LL;
  // sched: blocking = device BlockingSync + blocking event; event = blocking event only;
  //        auto = HIP defaults (what PyTorch does)
  const char* sched = argc > 4 ? argv[4] : "blocking";
  if (std::strcmp(sched, "blocking") == 0) CHECK(hipSetDeviceFlags(hipDeviceScheduleBlockingSync));
  int khz = 0;  // wall_clock64 rate
  CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
  const long long ticks_per_ms = khz;
  hipStream_t s;
  CHECK(hipStreamCreate(&s));
  hipEvent_t ev;
  unsigned ev_flags = hipEventDisableTiming;
  if (std::strcmp(sched, "auto") != 0) ev_flags |= hipEventBlockingSync;
  CHECK(hipEventCreateWithFlags(&ev, ev_flags));
  hipLaunchKernelGGL(spin_ticks, dim3(1), dim3(1), 0, s, ticks_per_ms);  // warm-up
  CHECK(hipGetLastError());
  CHECK(hipStreamSynchronize(s));
  auto w0 = std::chrono::steady_clock::now();
  double c0 = cpu_seconds();
  double t0 = cpu_seconds(RUSAGE_THREAD);
  for (int i = 0; i < iters; ++i) {
    hipLaunchKernelGGL(spin_ticks, dim3(1), dim3(1), 0, s, ns / 1000000LL * ticks_per_ms);
    CHECK(hipGetLastError());
    CHECK(hipEventRecord(ev, s));
    CHECK(hipEventSynchronize(ev));
  }
  double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
  double cpu = cpu_seconds() - c0;
  double tcpu = cpu_seconds(RUSAGE_THREAD) - t0;
  std::printf("EVWAIT wall_s=%.3f cpu_s=%.3f cpu_pct=%.1f wait_thread_cpu_pct=%.1f\n", wall, cpu, 100.0 * cpu / wall,
              100.0 * tcpu / wall);
  std::fflush(stdout);
  int idle_s = argc > 3 ? std::atoi(argv[3]) : 0;
  if (idle_s > 0) {
    c0 = cpu_seconds();
    std::this_thread::sleep_for(std::chrono::seconds(idle_s));
    cpu = cpu_seconds() - c0;
    std::printf("IDLE wall_s=%d cpu_s=%.3f cpu_pct=%.1f\n", idle_s, cpu, 100.0 * cpu / idle_s);
  }
  CHECK(hipEventDestroy(ev));
  CHECK(hipStreamDestroy(s));
  return 0;
}

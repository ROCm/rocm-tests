// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Concurrent host-to-device copies, verified on the GPU.
//
// Several processes per GPU, each with several threads, copy 2-8 MiB host
// buffers with hipMemcpyAsync. A kernel compares every 32-bit word of the
// destination with the pattern the CPU wrote. Every process opens all visible
// GPUs and copies to one of them.
//
// --source selects the host memory:
//   pageable  ordinary memory (default)
//   pinned    hipHostMalloc memory; its pages never move, so it is a control
//
// Source pages change while other copies run:
//   - Each thread releases a buffer's pages (MADV_DONTNEED) every
//     --purge-every copies, as an allocator does, and refills it. Not done
//     for pinned memory.
//   - With --free-gb N, helper processes fill host memory until about N GB is
//     available, then keep fragmenting and reallocating it so that the kernel
//     compacts memory and migrates pages. The copy phase starts only after
//     the target is reached.
//
// Exit status: 0 PASS, 1 FAIL (corrupted copy), 2 ERROR,
//              3 INCONCLUSIVE (pressure requested but too few pages migrated).

#include <hip/hip_runtime.h>

#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <new>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifndef MADV_POPULATE_WRITE
#define MADV_POPULATE_WRITE 23
#endif

namespace {

constexpr size_t kPage = 4096;
constexpr size_t kMiB = size_t{1} << 20;
constexpr size_t kGiB = size_t{1} << 30;
constexpr uint32_t kMix = 2654435761u;
constexpr int kSlots = 4;
constexpr int kMaxReports = 20;
constexpr int kInitTimeoutSecs = 180;
constexpr int kRampTimeoutSecs = 600;
constexpr int kDrainTimeoutSecs = 180;

struct Options {
  bool pinned = false;
  int seconds = 60;
  int procs_per_gpu = 2;
  int threads = 4;
  size_t min_mb = 2;
  size_t max_mb = 8;
  int purge_every = 8;
  size_t free_gb = 0;
  int pressure_procs = 16;
  uint64_t min_migrations = 1000000;
};

struct Shared {
  std::atomic<int> devices{0};
  std::atomic<int> ready{0};
  std::atomic<bool> start{false};
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> copies{0};
  std::atomic<uint64_t> bad_copies{0};
  std::atomic<uint64_t> purges{0};
};

Shared* g_shared = nullptr;

double Now() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

void SleepMs(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

// Value of "<key> <n>" or "<key>: <n>" in a /proc file; 0 when absent.
uint64_t ProcValue(const char* path, const std::string& key) {
  FILE* f = std::fopen(path, "r");
  if (!f) return 0;
  char name[128];
  uint64_t value = 0, found = 0;
  char line[256];
  while (std::fgets(line, sizeof(line), f)) {
    if (std::sscanf(line, "%127s %" SCNu64, name, &value) == 2 && key == name) {
      found = value;
      break;
    }
  }
  std::fclose(f);
  return found;
}

size_t AvailableBytes() { return ProcValue("/proc/meminfo", "MemAvailable:") * 1024; }
uint64_t MigratedPages() { return ProcValue("/proc/vmstat", "pgmigrate_success"); }

void HipCheck(hipError_t err, const char* what) {
  if (err == hipSuccess) return;
  std::fprintf(stderr, "[%d] %s: %s\n", getpid(), what, hipGetErrorString(err));
  std::fflush(stderr);
  _exit(2);
}

struct CheckResult {
  uint64_t bad_words;
  uint64_t first_bad;
};

__global__ void VerifyKernel(const uint32_t* data, size_t words, uint32_t key, CheckResult* out) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < words; i += stride) {
    if (data[i] != static_cast<uint32_t>(i) * kMix + key) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&out->bad_words), 1ull);
      atomicMin(reinterpret_cast<unsigned long long*>(&out->first_bad), static_cast<unsigned long long>(i));
    }
  }
}

// ---------------------------------------------------------------- copy side

void CopyThread(const Options& opt, int device, unsigned seed) {
  HipCheck(hipSetDevice(device), "hipSetDevice");
  hipStream_t stream;
  HipCheck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), "hipStreamCreateWithFlags");
  const size_t max_bytes = opt.max_mb * kMiB;
  uint32_t* dst = nullptr;
  CheckResult* dev_check = nullptr;
  HipCheck(hipMalloc(&dst, max_bytes), "hipMalloc");
  HipCheck(hipMalloc(&dev_check, sizeof(CheckResult)), "hipMalloc");

  void* pool = nullptr;
  if (opt.pinned) {
    HipCheck(hipHostMalloc(&pool, max_bytes * kSlots, hipHostMallocDefault), "hipHostMalloc");
  } else {
    pool = mmap(nullptr, max_bytes * kSlots, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (pool == MAP_FAILED) {
      std::perror("mmap copy buffers");
      _exit(2);
    }
    (void)madvise(pool, max_bytes * kSlots, MADV_NOHUGEPAGE);
  }

  std::mt19937 rng(seed);
  std::uniform_int_distribution<size_t> pick_slot(0, kSlots - 1);
  std::uniform_int_distribution<size_t> pick_words(opt.min_mb * kMiB / 4, max_bytes / 4);

  g_shared->ready.fetch_add(1);
  while (!g_shared->start.load() && !g_shared->stop.load()) SleepMs(5);

  for (uint64_t it = 0; !g_shared->stop.load(); ++it) {
    auto* src = reinterpret_cast<uint32_t*>(static_cast<char*>(pool) + pick_slot(rng) * max_bytes);
    if (!opt.pinned && opt.purge_every > 0 && it % opt.purge_every == static_cast<uint64_t>(opt.purge_every) - 1) {
      if (madvise(src, max_bytes, MADV_DONTNEED) != 0) {
        std::perror("madvise MADV_DONTNEED");
        _exit(2);
      }
      g_shared->purges.fetch_add(1);
    }
    const size_t words = pick_words(rng);
    const uint32_t key = rng();
    for (size_t i = 0; i < words; ++i) src[i] = static_cast<uint32_t>(i) * kMix + key;

    const CheckResult clean{0, UINT64_MAX};
    CheckResult check = clean;
    HipCheck(hipMemcpy(dev_check, &clean, sizeof(clean), hipMemcpyHostToDevice), "reset check");
    HipCheck(hipMemcpyAsync(dst, src, words * 4, hipMemcpyHostToDevice, stream), "hipMemcpyAsync");
    VerifyKernel<<<512, 256, 0, stream>>>(dst, words, key, dev_check);
    HipCheck(hipGetLastError(), "VerifyKernel");
    HipCheck(hipStreamSynchronize(stream), "hipStreamSynchronize");
    HipCheck(hipMemcpy(&check, dev_check, sizeof(check), hipMemcpyDeviceToHost), "read check");

    g_shared->copies.fetch_add(1);
    if (check.bad_words != 0 && g_shared->bad_copies.fetch_add(1) < kMaxReports) {
      std::printf("MISMATCH device=%d copy=%" PRIu64 " bytes=%zu bad_words=%" PRIu64 " first_bad_byte=%" PRIu64 "\n",
                  device, it, words * 4, check.bad_words, check.first_bad * 4);
      std::fflush(stdout);
    }
  }
  HipCheck(hipStreamDestroy(stream), "hipStreamDestroy");
  HipCheck(hipFree(dst), "hipFree");
  HipCheck(hipFree(dev_check), "hipFree");
  if (opt.pinned) {
    HipCheck(hipHostFree(pool), "hipHostFree");
  } else {
    munmap(pool, max_bytes * kSlots);
  }
}

int CopyProcess(const Options& opt, int device, int index) {
  std::vector<std::thread> threads;
  for (int t = 0; t < opt.threads; ++t) threads.emplace_back(CopyThread, opt, device, 1000u * index + t + 1);
  for (auto& t : threads) t.join();
  return 0;
}

// ------------------------------------------------------------ pressure side

struct Chunk {
  char* ptr;
  bool huge;
  bool fragmented;
};

bool AddChunk(std::deque<Chunk>* chunks, bool huge) {
  void* p = mmap(nullptr, kGiB, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (p == MAP_FAILED) return false;
  (void)madvise(p, kGiB, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
  char* c = static_cast<char*>(p);
  if (madvise(p, kGiB, MADV_POPULATE_WRITE) != 0) {  // needs Linux 5.14
    for (size_t off = 0; off < kGiB; off += kPage) c[off] = 1;
  }
  chunks->push_back({c, huge, false});
  return true;
}

// Fill host memory, then keep it fragmented: releasing every other small page
// leaves no free 2 MiB block, so the next huge-page chunk forces compaction.
int PressureProcess(const Options& opt) {
  if (FILE* f = std::fopen("/proc/self/oom_score_adj", "w")) {
    std::fputs("1000", f);  // first choice for the OOM killer
    std::fclose(f);
  }
  const size_t low = opt.free_gb * kGiB;
  // Each process can add one chunk at the same time without going below `low`.
  const size_t high = low + opt.pressure_procs * kGiB;
  std::deque<Chunk> chunks;
  for (uint64_t n = 0; !g_shared->stop.load();) {
    const size_t avail = AvailableBytes();
    if (avail < low && !chunks.empty()) {
      munmap(chunks.front().ptr, kGiB);
      chunks.pop_front();
    } else if (avail > high) {
      const bool ramping = !g_shared->start.load();
      if (!AddChunk(&chunks, ramping ? n % 3 == 0 : n % 2 == 0)) SleepMs(100);
      ++n;
    } else {
      auto it = std::find_if(chunks.begin(), chunks.end(), [](const Chunk& c) { return !c.huge && !c.fragmented; });
      if (it != chunks.end()) {
        for (size_t off = 0; off < kGiB; off += 2 * kPage) (void)madvise(it->ptr + off, kPage, MADV_DONTNEED);
        it->fragmented = true;
      } else if (!chunks.empty()) {
        munmap(chunks.front().ptr, kGiB);
        chunks.pop_front();
      } else {
        SleepMs(50);
      }
    }
  }
  return 0;
}

// ------------------------------------------------------------------- parent

template <typename Fn>
pid_t Spawn(Fn fn) {
  std::fflush(nullptr);
  const pid_t parent = getpid();
  const pid_t pid = fork();
  if (pid != 0) return pid;
  prctl(PR_SET_PDEATHSIG, SIGKILL);  // do not outlive the parent
  if (getppid() != parent) _exit(2);
  const int rc = fn();
  std::fflush(nullptr);
  _exit(rc);
}

void KillAll(const std::vector<pid_t>& pids) {
  for (pid_t p : pids) {
    if (p > 0) kill(p, SIGKILL);
  }
  for (pid_t p : pids) {
    if (p > 0) waitpid(p, nullptr, 0);
  }
}

// Reap exited children (their entry becomes 0); returns false on any failure.
bool ReapOk(std::vector<pid_t>* pids, const char* what) {
  bool ok = true;
  for (pid_t& p : *pids) {
    int status = 0;
    if (p <= 0 || waitpid(p, &status, WNOHANG) != p) continue;
    p = 0;
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
      std::fprintf(stderr, "%s process ended with wait status 0x%x\n", what, status);
      ok = false;
    }
  }
  return ok;
}

bool AllReaped(const std::vector<pid_t>& pids) {
  return std::all_of(pids.begin(), pids.end(), [](pid_t p) { return p == 0; });
}

bool ParseOptions(int argc, char** argv, Options* o) {
  for (int i = 1; i < argc; i += 2) {
    if (i + 1 >= argc) return false;
    const std::string key = argv[i];
    if (key == "--source") {
      const std::string source = argv[i + 1];
      if (source != "pageable" && source != "pinned") return false;
      o->pinned = source == "pinned";
      continue;
    }
    char* end = nullptr;
    const long long v = std::strtoll(argv[i + 1], &end, 10);
    if (*end != '\0' || v < 0) return false;
    if (key == "--seconds") o->seconds = static_cast<int>(v);
    else if (key == "--procs-per-gpu") o->procs_per_gpu = static_cast<int>(v);
    else if (key == "--threads") o->threads = static_cast<int>(v);
    else if (key == "--min-mb") o->min_mb = v;
    else if (key == "--max-mb") o->max_mb = v;
    else if (key == "--purge-every") o->purge_every = static_cast<int>(v);
    else if (key == "--free-gb") o->free_gb = v;
    else if (key == "--pressure-procs") o->pressure_procs = static_cast<int>(v);
    else if (key == "--min-migrations") o->min_migrations = v;
    else return false;
  }
  return o->seconds > 0 && o->procs_per_gpu > 0 && o->threads > 0 && o->min_mb > 0 && o->max_mb >= o->min_mb &&
         o->pressure_procs > 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  if (!ParseOptions(argc, argv, &opt)) {
    std::fprintf(stderr,
                 "usage: %s [--source pageable|pinned] [--seconds N]\n"
                 "          [--procs-per-gpu N] [--threads N] [--min-mb N] [--max-mb N]\n"
                 "          [--purge-every N] [--free-gb N] [--pressure-procs N] [--min-migrations N]\n",
                 argv[0]);
    return 2;
  }
  void* mem = mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
  if (mem == MAP_FAILED) {
    std::perror("mmap shared state");
    return 2;
  }
  g_shared = new (mem) Shared();

  // The parent never initialises HIP, so forking stays safe.
  int status = 0;
  const pid_t probe = Spawn([]() {
    int n = 0;
    HipCheck(hipGetDeviceCount(&n), "hipGetDeviceCount");
    g_shared->devices.store(n);
    return 0;
  });
  if (probe < 0 || waitpid(probe, &status, 0) != probe || status != 0 || g_shared->devices.load() < 1) {
    std::printf("RESULT ERROR no HIP device\n");
    return 2;
  }
  const int devices = g_shared->devices.load();
  std::printf("CONFIG source=%s gpus=%d procs_per_gpu=%d threads=%d size_mb=%zu-%zu purge_every=%d free_gb=%zu seconds=%d\n",
              opt.pinned ? "pinned" : "pageable", devices, opt.procs_per_gpu, opt.threads, opt.min_mb, opt.max_mb,
              opt.purge_every, opt.free_gb, opt.seconds);

  std::vector<pid_t> workers, hogs;
  auto fail = [&](const char* why) {
    g_shared->stop.store(true);
    KillAll(hogs);
    KillAll(workers);
    std::printf("RESULT ERROR %s\n", why);
    return 2;
  };

  for (int i = 0; i < devices * opt.procs_per_gpu; ++i) {
    workers.push_back(Spawn([&]() { return CopyProcess(opt, i % devices, i); }));
    if (workers.back() < 0) return fail("fork failed");
  }
  const int expected = devices * opt.procs_per_gpu * opt.threads;
  for (double t0 = Now(); g_shared->ready.load() < expected; SleepMs(50)) {
    if (!ReapOk(&workers, "copy") || Now() - t0 > kInitTimeoutSecs) {
      return fail("copy processes did not start");
    }
  }

  double ramp_secs = 0;
  if (opt.free_gb > 0) {
    for (int i = 0; i < opt.pressure_procs; ++i) {
      hogs.push_back(Spawn([&]() { return PressureProcess(opt); }));
      if (hogs.back() < 0) return fail("fork failed");
    }
    const double t0 = Now();
    while (AvailableBytes() > (opt.free_gb + opt.pressure_procs) * kGiB) {
      if (!ReapOk(&hogs, "pressure")) return fail("a pressure process was killed");
      if (Now() - t0 > kRampTimeoutSecs) return fail("host memory did not reach the --free-gb target");
      SleepMs(200);
    }
    ramp_secs = Now() - t0;
  }

  const uint64_t migrated_before = MigratedPages();
  size_t min_avail = AvailableBytes();
  g_shared->start.store(true);
  const char* error = nullptr;
  for (double t0 = Now(); Now() - t0 < opt.seconds && !error; SleepMs(200)) {
    min_avail = std::min(min_avail, AvailableBytes());
    if (!ReapOk(&workers, "copy")) error = "a copy process failed";
    if (!ReapOk(&hogs, "pressure")) error = "a pressure process was killed";
  }
  const uint64_t migrated = MigratedPages() - migrated_before;
  g_shared->stop.store(true);
  KillAll(hogs);
  for (double t0 = Now(); !AllReaped(workers) && !error; SleepMs(50)) {
    if (!ReapOk(&workers, "copy")) error = "a copy process failed";
    if (Now() - t0 > kDrainTimeoutSecs) error = "copy processes did not finish";
  }
  KillAll(workers);

  const uint64_t copies = g_shared->copies.load();
  const uint64_t bad = g_shared->bad_copies.load();
  std::printf("STATS copies=%" PRIu64 " bad_copies=%" PRIu64 " purges=%" PRIu64 " pages_migrated=%" PRIu64
              " min_available_gb=%zu ramp_secs=%.0f\n",
              copies, bad, g_shared->purges.load(), migrated, min_avail / kGiB, ramp_secs);
  if (bad > 0) {
    std::printf("RESULT FAIL\n");
    return 1;
  }
  if (error || copies == 0) {
    std::printf("RESULT ERROR %s\n", error ? error : "no copy completed");
    return 2;
  }
  if (opt.free_gb > 0 && migrated < opt.min_migrations) {
    std::printf("RESULT INCONCLUSIVE fewer than %" PRIu64 " pages migrated\n", opt.min_migrations);
    return 3;
  }
  std::printf("RESULT PASS\n");
  return 0;
}

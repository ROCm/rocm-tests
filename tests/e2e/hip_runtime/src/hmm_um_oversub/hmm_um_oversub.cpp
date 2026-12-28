// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
 * HMM Unified Memory Oversubscription Suite
 *
 * One binary, selected by --subtest:
 *   touch, xnack0, writers, sysalloc, sparse, prefetch, advise, peer,
 *   thrash, procs, oom
 *
 * Every subtest runs at 1.25x VRAM. Only touch accepts --factor, and only
 * 1.25 has been validated on hardware.
 *
 * Exit codes: 0 pass, 1 fail, 2 setup error.
 *
 * Fault-driven subtests need a discrete XNACK-capable Instinct GPU
 * (gfx90a / gfx942 / gfx950), HSA_XNACK=1 (except xnack0), amdgpu.noretry=0,
 * and a binary built with --offload-arch=<gfx>:xnack+.
 *
 * A pass needs correct data AND evidence from the KFD per-process counters
 * that the intended path ran: page_out > 0 when chunks are prefetched (the
 * buffer was evicted from VRAM), faults > 0 when they are not (the GPU took
 * recoverable page faults). Missing evidence is exit 2, never a pass.
 */

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#define getpid _getpid
#else
#include <dirent.h>
#include <fcntl.h>
#include <spawn.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

constexpr int kExitPass = 0;
constexpr int kExitFail = 1;
constexpr int kExitSetup = 2;
constexpr size_t kPageBytes = 4096;
constexpr size_t kMinFreeRamBytes = 16ull << 30;  // leave 16 GiB free
constexpr size_t kMinChunkBytes = 16ull << 20;
constexpr unsigned kPatternMul = 2654435761u;
constexpr unsigned kPatternMulHi = 0x9E3779B1u;
constexpr unsigned kCpuMarkBase = 0xC0000000u;

// HIP's id for "no device" in the list hipMemRangeGetAttribute returns for
// hipMemRangeAttributeAccessedBy. hip_runtime_api.h defines it as a macro on
// current ROCm; the value is part of the API.
#if defined(hipInvalidDeviceId)
constexpr int kInvalidDeviceId = hipInvalidDeviceId;
#else
constexpr int kInvalidDeviceId = -2;
#endif

#define HIP_OR_SETUP(call)                                                   \
  do {                                                                       \
    hipError_t _st = (call);                                                 \
    if (_st != hipSuccess) {                                                 \
      std::fprintf(stderr, "SETUP HIP error %d (%s) at %s:%d\n",             \
                   static_cast<int>(_st), hipGetErrorString(_st), __FILE__,  \
                   __LINE__);                                                \
      return kExitSetup;                                                     \
    }                                                                        \
  } while (0)

#define HIP_OR_FAIL(call)                                                    \
  do {                                                                       \
    hipError_t _st = (call);                                                 \
    if (_st != hipSuccess) {                                                 \
      std::fprintf(stderr, "FAIL HIP error %d (%s) at %s:%d\n",              \
                   static_cast<int>(_st), hipGetErrorString(_st), __FILE__,  \
                   __LINE__);                                                \
      return kExitFail;                                                      \
    }                                                                        \
  } while (0)

// Element value for global index idx. The high half of the index is mixed in
// so the pattern does not repeat every 2^32 elements (16 GiB); a page landing
// a multiple of 16 GiB away would otherwise read back as correct.
__host__ __device__ inline uint32_t pattern_at(size_t idx, uint32_t seed) {
  const uint32_t lo = static_cast<uint32_t>(idx) * kPatternMul;
  const uint32_t hi = static_cast<uint32_t>(idx >> 32) * kPatternMulHi;
  return (lo ^ hi) + seed;
}

__global__ void fill_u32(uint32_t* p, size_t n, size_t base, uint32_t seed) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (; i < n; i += step)
    p[i] = pattern_at(base + i, seed);
}

__global__ void verify_u32(const uint32_t* p, size_t n, size_t base,
                           uint32_t seed, unsigned* err) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (; i < n; i += step) {
    if (p[i] != pattern_at(base + i, seed))
      atomicAdd(err, 1u);
  }
}

// Touches only global indices that are multiples of stride.
__global__ void fill_u32_strided(uint32_t* p, size_t n, size_t base,
                                 size_t stride, uint32_t seed) {
  const size_t first = (stride - base % stride) % stride;
  size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = first + k * stride; i < n; i += step * stride)
    p[i] = pattern_at(base + i, seed);
}

__global__ void verify_u32_strided(const uint32_t* p, size_t n, size_t base,
                                   size_t stride, uint32_t seed,
                                   unsigned* err) {
  const size_t first = (stride - base % stride) % stride;
  size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = first + k * stride; i < n; i += step * stride) {
    if (p[i] != pattern_at(base + i, seed))
      atomicAdd(err, 1u);
  }
}

// After CPU and GPU wrote the same pages: every word must hold the GPU value
// for this round, except page-head words, which may instead hold the CPU mark.
// base is the global element index of p[0]. Each accepted CPU mark is counted
// in *marks, so the caller can require that CPU writes really landed instead of
// only allowing them.
__global__ void verify_u32_or_cpu_mark(const uint32_t* p, size_t n, size_t base,
                                       uint32_t seed, size_t mark_stride,
                                       unsigned* err, unsigned* marks) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t step = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (; i < n; i += step) {
    const size_t gi = base + i;
    const uint32_t v = p[i];
    if (v == pattern_at(gi, seed))
      continue;
    if ((gi % mark_stride) == 0 &&
        v == (kCpuMarkBase ^ static_cast<uint32_t>(gi))) {
      atomicAdd(marks, 1u);
      continue;
    }
    atomicAdd(err, 1u);
  }
}

struct Options {
  std::string subtest;
  int device = 0;
  int duration_sec = 1800;   // thrash default 30 min
  int nprocs = 4;            // procs default
  uint32_t seed = 0xA17Bu;
  std::string results_dir = "results";
  // Only 1.25 has been validated on hardware. 2 and 4 are opt-in through
  // --factor: at 4x a 256 GiB GPU needs a 1 TiB managed buffer, which has
  // never been run.
  std::vector<double> factors = {1.25};
  // A single kernel over a >VRAM buffer hung for >2 h on MI325X with the GPU
  // idle, so every walk is chunked and each step is time-bounded.
  size_t chunk_bytes = 4ull << 30;
  int stall_sec = 300;       // per-step wall budget; 0 disables the watchdog
  bool prefetch_chunks = true;
};

void usage(const char* argv0) {
  std::fprintf(stderr,
               "Usage: %s --subtest <name> [--device N] [--duration-sec N]\n"
               "          [--nprocs N] [--seed N] [--results-dir DIR]\n"
               "          [--factor F]...   (touch only; repeatable; default 1.25;\n"
               "                             2 and 4 are opt-in, not validated)\n"
               "          [--chunk-mib N] [--stall-sec N] [--no-prefetch]\n"
               "\n"
               "Subtests: touch xnack0 writers sysalloc sparse prefetch advise\n"
               "          peer thrash procs oom\n"
               "Exit: 0 pass, 1 fail, 2 setup.\n",
               argv0);
}

bool parse_args(int argc, char** argv, Options& opt) {
  bool have_factor = false;
  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    auto need = [&](const char* flag) -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", flag);
        return nullptr;
      }
      return argv[++i];
    };
    if (std::strcmp(a, "--subtest") == 0) {
      const char* v = need(a);
      if (!v)
        return false;
      opt.subtest = v;
    } else if (std::strcmp(a, "--device") == 0) {
      const char* v = need(a);
      if (!v)
        return false;
      opt.device = std::atoi(v);
      if (opt.device < 0) {
        std::fprintf(stderr, "--device must be >= 0\n");
        return false;
      }
    } else if (std::strcmp(a, "--duration-sec") == 0) {
      const char* v = need(a);
      if (!v)
        return false;
      opt.duration_sec = std::atoi(v);
    } else if (std::strcmp(a, "--nprocs") == 0) {
      const char* v = need(a);
      if (!v)
        return false;
      opt.nprocs = std::atoi(v);
    } else if (std::strcmp(a, "--seed") == 0) {
      const char* v = need(a);
      if (!v)
        return false;
      opt.seed = static_cast<uint32_t>(std::strtoul(v, nullptr, 0));
    } else if (std::strcmp(a, "--results-dir") == 0) {
      const char* v = need(a);
      if (!v)
        return false;
      opt.results_dir = v;
    } else if (std::strcmp(a, "--factor") == 0) {
      const char* v = need(a);
      if (!v)
        return false;
      if (!have_factor) {
        opt.factors.clear();
        have_factor = true;
      }
      opt.factors.push_back(std::atof(v));
    } else if (std::strcmp(a, "--chunk-mib") == 0) {
      const char* v = need(a);
      if (!v)
        return false;
      long long mib = std::strtoll(v, nullptr, 0);
      if (mib < 16) {
        std::fprintf(stderr, "--chunk-mib must be >= 16\n");
        return false;
      }
      opt.chunk_bytes = static_cast<size_t>(mib) << 20;
    } else if (std::strcmp(a, "--stall-sec") == 0) {
      const char* v = need(a);
      if (!v)
        return false;
      opt.stall_sec = std::atoi(v);
      if (opt.stall_sec < 0) {
        std::fprintf(stderr, "--stall-sec must be >= 0\n");
        return false;
      }
    } else if (std::strcmp(a, "--no-prefetch") == 0) {
      opt.prefetch_chunks = false;
    } else if (std::strcmp(a, "--help") == 0 || std::strcmp(a, "-h") == 0) {
      usage(argv[0]);
      std::exit(kExitSetup);
    } else {
      std::fprintf(stderr, "unknown arg: %s\n", a);
      return false;
    }
  }
  if (opt.subtest.empty()) {
    std::fprintf(stderr, "--subtest is required\n");
    return false;
  }
  return true;
}

size_t host_ram_total_bytes() {
#if defined(_WIN32)
  return 0;
#else
  long pages = sysconf(_SC_PHYS_PAGES);
  long psz = sysconf(_SC_PAGE_SIZE);
  if (pages <= 0 || psz <= 0)
    return 0;
  return static_cast<size_t>(pages) * static_cast<size_t>(psz);
#endif
}

size_t host_ram_avail_bytes() {
#if defined(_WIN32)
  return 0;
#else
  long pages = sysconf(_SC_AVPHYS_PAGES);
  long psz = sysconf(_SC_PAGE_SIZE);
  if (pages <= 0 || psz <= 0)
    return 0;
  return static_cast<size_t>(pages) * static_cast<size_t>(psz);
#endif
}

size_t host_ram_for_sizing() {
  size_t ram = host_ram_avail_bytes();
  return ram != 0 ? ram : host_ram_total_bytes();
}

// VmSize from /proc/self/status, in bytes. 0 if the field is missing.
size_t proc_vm_size_bytes() {
#if defined(_WIN32)
  return 0;
#else
  FILE* f = std::fopen("/proc/self/status", "r");
  if (!f)
    return 0;
  char line[256];
  unsigned long kb = 0;
  while (std::fgets(line, sizeof(line), f)) {
    if (std::sscanf(line, "VmSize: %lu", &kb) == 1)
      break;
  }
  std::fclose(f);
  return static_cast<size_t>(kb) << 10;
#endif
}

int read_amdgpu_noretry(int& out_value) {
#if defined(_WIN32)
  (void)out_value;
  return -1;
#else
  FILE* f = std::fopen("/sys/module/amdgpu/parameters/noretry", "r");
  if (!f)
    return -1;
  int nr = 0;
  int rc = std::fscanf(f, "%d", &nr);
  std::fclose(f);
  if (rc != 1)
    return -1;
  out_value = nr;
  return 0;
#endif
}

// KFD per-process counters, summed over every GPU this process opened:
// /sys/class/kfd/kfd/proc/<pid>/counters_<gpu_id>/{faults,page_in,page_out}.
// Only this process's directory is read; another process's migrations must
// not count as evidence for this one. Docker runs need --pid=host.
struct KfdCounters {
  bool ok = false;
  long long faults = 0;
  long long page_in = 0;
  long long page_out = 0;
};

#if !defined(_WIN32)
bool read_ll(const std::string& path, long long& v) {
  FILE* f = std::fopen(path.c_str(), "r");
  if (!f)
    return false;
  int rc = std::fscanf(f, "%lld", &v);
  std::fclose(f);
  return rc == 1;
}
#endif

KfdCounters read_kfd_counters() {
  KfdCounters c;
#if !defined(_WIN32)
  const std::string base =
      "/sys/class/kfd/kfd/proc/" + std::to_string(static_cast<long>(getpid()));
  DIR* d = opendir(base.c_str());
  if (!d)
    return c;
  while (dirent* e = readdir(d)) {
    if (std::strncmp(e->d_name, "counters_", 9) != 0)
      continue;
    const std::string dir = base + "/" + e->d_name;
    long long f = 0, pi = 0, po = 0;
    if (read_ll(dir + "/faults", f) && read_ll(dir + "/page_in", pi) &&
        read_ll(dir + "/page_out", po)) {
      c.faults += f;
      c.page_in += pi;
      c.page_out += po;
      c.ok = true;
    }
  }
  closedir(d);
#endif
  return c;
}

// What the KFD counters must show for a walk to count.
//   Eviction           page_out rose: the buffer was pushed out of VRAM.
//   Faults             faults rose: the GPU took recoverable page faults.
//   FaultsAndEviction  both rose.
//   FaultsNoEviction   faults rose and page_out did NOT: the data stayed in
//                      VRAM. A page_out here is a FAIL, not a setup problem,
//                      because nothing should have had to leave VRAM.
enum class Evidence {
  None,
  Eviction,
  Faults,
  FaultsAndEviction,
  FaultsNoEviction
};

const char* evidence_path_name(Evidence need) {
  return need == Evidence::Eviction ? "eviction" : "page-fault";
}

int check_evidence(Evidence need, const KfdCounters& before,
                   const KfdCounters& after, const char* tag) {
  if (need == Evidence::None) {
    // No requirement, but every walk still logs what the counters saw so a
    // pass can be read against real migration and fault numbers.
    if (before.ok && after.ok) {
      std::printf("  [%s] kfd delta faults=%lld page_in=%lld page_out=%lld\n",
                  tag, after.faults - before.faults,
                  after.page_in - before.page_in,
                  after.page_out - before.page_out);
      std::fflush(stdout);
    }
    return kExitPass;
  }
  if (!before.ok || !after.ok) {
    std::fprintf(stderr,
                 "SETUP: [%s] KFD counters unreadable under "
                 "/sys/class/kfd/kfd/proc/%ld; cannot show that the %s path "
                 "ran (in Docker, run with --pid=host)\n",
                 tag, static_cast<long>(getpid()), evidence_path_name(need));
    return kExitSetup;
  }
  const long long df = after.faults - before.faults;
  const long long dpi = after.page_in - before.page_in;
  const long long dpo = after.page_out - before.page_out;
  std::printf("  [%s] kfd delta faults=%lld page_in=%lld page_out=%lld\n", tag,
              df, dpi, dpo);
  std::fflush(stdout);
  const bool need_evict =
      need == Evidence::Eviction || need == Evidence::FaultsAndEviction;
  const bool need_faults = need == Evidence::Faults ||
                           need == Evidence::FaultsAndEviction ||
                           need == Evidence::FaultsNoEviction;
  if (need_evict && dpo <= 0) {
    std::fprintf(stderr,
                 "SETUP: [%s] page_out did not increase; the buffer was never "
                 "evicted from VRAM, so oversubscription was not exercised\n",
                 tag);
    return kExitSetup;
  }
  if (need_faults && df <= 0) {
    std::fprintf(stderr,
                 "SETUP: [%s] no recoverable GPU page faults recorded; the HMM "
                 "fault path was not exercised\n",
                 tag);
    return kExitSetup;
  }
  if (need == Evidence::FaultsNoEviction && dpo > 0) {
    std::fprintf(stderr,
                 "FAIL: [%s] page_out rose by %lld although the data fits in "
                 "VRAM; it should have stayed resident\n",
                 tag, dpo);
    return kExitFail;
  }
  return kExitPass;
}

void launch_dims(size_t work_items, dim3& grid, dim3& block) {
  block = dim3(256);
  size_t need = (work_items + 255) / 256;
  if (need > 65535)
    need = 65535;
  if (need == 0)
    need = 1;
  grid = dim3(static_cast<unsigned>(need));
}

void format_pci(const hipDeviceProp_t& props, char* out, size_t out_size) {
  std::snprintf(out, out_size, "%04x:%02x:%02x.0", props.pciDomainID,
                props.pciBusID, props.pciDeviceID);
}

// PCI address of the GPU under test, for stall diagnostics. Set by
// require_fault_platform() before any watchdog thread exists.
std::string g_pci;

int require_fault_platform(int device, bool require_xnack1) {
  int ndev = 0;
  HIP_OR_SETUP(hipGetDeviceCount(&ndev));
  if (device >= ndev) {
    std::fprintf(stderr, "SETUP: --device %d but only %d GPU(s)\n", device,
                 ndev);
    return kExitSetup;
  }
  hipDeviceProp_t props{};
  HIP_OR_SETUP(hipGetDeviceProperties(&props, device));
  if (props.integrated) {
    std::fprintf(stderr,
                 "SETUP: integrated GPU (APU); discrete VRAM oversubscription "
                 "does not apply\n");
    return kExitSetup;
  }

  int noretry = 0;
  if (read_amdgpu_noretry(noretry) == 0 && noretry == 1) {
    std::fprintf(stderr,
                 "SETUP: amdgpu.noretry=1 blocks recoverable page-fault retry\n");
    return kExitSetup;
  }

  // The runtime reports the XNACK mode it actually enabled in the target ID.
  // HSA_XNACK alone proves nothing: main() sets it, and the driver can still
  // refuse XNACK (noretry auto, unsupported part).
  const bool xnack_on = std::strstr(props.gcnArchName, "xnack+") != nullptr;
  const char* xnack = std::getenv("HSA_XNACK");
  if (require_xnack1) {
    if (!xnack_on) {
      std::fprintf(stderr,
                   "SETUP: device reports %s; XNACK is not enabled for this "
                   "process (needs HSA_XNACK=1, amdgpu.noretry=0, and an "
                   "XNACK-capable part)\n",
                   props.gcnArchName);
      return kExitSetup;
    }
  } else {
    if (!xnack || std::strcmp(xnack, "0") != 0) {
      std::fprintf(stderr,
                   "SETUP: xnack0 requires HSA_XNACK=0 before HIP init (got "
                   "%s)\n",
                   xnack ? xnack : "<unset>");
      return kExitSetup;
    }
    if (xnack_on) {
      std::fprintf(stderr,
                   "SETUP: HSA_XNACK=0 but device still reports %s\n",
                   props.gcnArchName);
      return kExitSetup;
    }
  }

  char pci[32];
  format_pci(props, pci, sizeof(pci));
  g_pci = pci;
  std::printf("platform: device=%d name=%s gcn=%s pci=%s totalGlobalMem=%zu "
              "MiB integrated=%d HSA_XNACK=%s noretry=%d\n",
              device, props.name, props.gcnArchName, pci,
              static_cast<size_t>(props.totalGlobalMem) >> 20, props.integrated,
              xnack ? xnack : "<unset>", noretry);
  std::fflush(stdout);
  return kExitPass;
}

bool factor_fits(double factor, size_t vram_total, size_t ram_avail,
                 size_t& out_bytes) {
  if (factor < 1.01 || vram_total == 0)
    return false;
  double need = static_cast<double>(vram_total) * factor;
  if (need > static_cast<double>(SIZE_MAX))
    return false;
  size_t bytes = static_cast<size_t>(need);
  // Align down to uint32_t elements.
  bytes = (bytes / sizeof(uint32_t)) * sizeof(uint32_t);
  if (bytes <= vram_total)
    return false;
  if (ram_avail > 0 && bytes + kMinFreeRamBytes > ram_avail)
    return false;
  out_bytes = bytes;
  return true;
}

// ---- Stall diagnostics ------------------------------------------------------
//
// An intermittent 300 s stall at "fill chunk 0" failed oom and touch once, and
// its cause is still unknown because nothing was captured while it happened.
// When a step stalls, the watchdog now records what the system looked like
// before it exits, so the next one can be explained.

// Where diagnostics go. Set once in main() before any watchdog thread exists.
std::string g_results_dir = "results";

#if !defined(_WIN32)
bool mkdir_p(const std::string& path) {
  if (path.empty())
    return false;
  size_t pos = 0;
  while (pos <= path.size()) {
    size_t next = path.find('/', pos);
    if (next == std::string::npos)
      next = path.size();
    const std::string cur = path.substr(0, next);
    if (!cur.empty() && mkdir(cur.c_str(), 0775) != 0 && errno != EEXIST)
      return false;
    pos = next + 1;
  }
  return true;
}

// Append the start of a text file to out, or note why it cannot be read.
void append_file(FILE* out, const std::string& path, size_t max_bytes = 16384) {
  FILE* f = std::fopen(path.c_str(), "r");
  if (!f) {
    const int err = errno;
    std::fprintf(out, "%s: unreadable (errno=%d)\n", path.c_str(), err);
    return;
  }
  std::fprintf(out, "%s:\n", path.c_str());
  char buf[4096];
  size_t total = 0;
  size_t n = 0;
  while (total < max_bytes && (n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
    std::fwrite(buf, 1, n, out);
    total += n;
  }
  std::fprintf(out, "\n");
  std::fclose(f);
}

// Print "path = first line" for every file under dir, to a limited depth.
void dump_tree(FILE* out, const std::string& dir, int depth) {
  DIR* d = opendir(dir.c_str());
  if (!d) {
    const int err = errno;
    std::fprintf(out, "%s: cannot open (errno=%d)\n", dir.c_str(), err);
    return;
  }
  std::vector<std::string> names;
  while (dirent* e = readdir(d)) {
    if (e->d_name[0] != '.')
      names.emplace_back(e->d_name);
  }
  closedir(d);
  std::sort(names.begin(), names.end());
  for (const std::string& n : names) {
    const std::string path = dir + "/" + n;
    struct stat st {};
    if (stat(path.c_str(), &st) != 0)
      continue;
    if (S_ISDIR(st.st_mode)) {
      if (depth > 0)
        dump_tree(out, path, depth - 1);
      continue;
    }
    char line[256] = "";
    if (FILE* f = std::fopen(path.c_str(), "r")) {
      if (!std::fgets(line, sizeof(line), f))
        line[0] = '\0';
      std::fclose(f);
      line[std::strcspn(line, "\r\n")] = '\0';
    } else {
      std::snprintf(line, sizeof(line), "<unreadable errno=%d>", errno);
    }
    std::fprintf(out, "%s = %s\n", path.c_str(), line);
  }
}

// Run `timeout -k 2 <sec> argv...` with stdout and stderr in out_path.
// posix_spawn (not fork) keeps this cheap even though this process maps
// hundreds of GiB. `timeout` bounds the command, so a hung dmesg or amd-smi
// cannot hold up the exit.
void run_to_file(const std::string& out_path, int sec,
                 const std::vector<std::string>& argv) {
  std::vector<std::string> full = {"timeout", "-k", "2", std::to_string(sec)};
  full.insert(full.end(), argv.begin(), argv.end());
  std::vector<char*> cargv;
  for (std::string& s : full)
    cargv.push_back(const_cast<char*>(s.c_str()));
  cargv.push_back(nullptr);

  posix_spawn_file_actions_t fa;
  posix_spawn_file_actions_init(&fa);
  posix_spawn_file_actions_addopen(&fa, 1, out_path.c_str(),
                                   O_WRONLY | O_CREAT | O_TRUNC, 0664);
  posix_spawn_file_actions_adddup2(&fa, 1, 2);
  pid_t pid = 0;
  const int rc = posix_spawnp(&pid, "timeout", &fa, nullptr, cargv.data(),
                              environ);
  posix_spawn_file_actions_destroy(&fa);
  if (rc != 0) {
    if (FILE* f = std::fopen(out_path.c_str(), "w")) {
      std::fprintf(f, "could not start %s (posix_spawn error %d)\n",
                   argv.empty() ? "?" : argv[0].c_str(), rc);
      std::fclose(f);
    }
    return;
  }
  int status = 0;
  (void)waitpid(pid, &status, 0);
}

std::string path_safe(const std::string& s) {
  std::string out;
  for (char c : s) {
    out += (std::isalnum(static_cast<unsigned char>(c)) || c == '-' ||
            c == '_' || c == '.')
               ? c
               : '_';
  }
  return out.empty() ? std::string("stall") : out;
}

// One snapshot cannot tell a slow step from a wedged one. Three samples, 5 s
// apart: KFD counters that still rise mean pages are still moving.
// gpu_busy_percent counts the GFX engine only, so it shows whether a kernel is
// executing; migration by the driver and SDMA (prefetch) reads 0 there.
void write_progress_samples(const std::string& path, long pid) {
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f)
    return;
  const std::string kfd = "/sys/class/kfd/kfd/proc/" + std::to_string(pid);
  const std::string busy_path =
      g_pci.empty() ? std::string()
                    : "/sys/bus/pci/devices/" + g_pci + "/gpu_busy_percent";
  std::fprintf(f,
               "test GPU pci=%s (gpu_busy_percent is the GFX engine only; "
               "prefetch/SDMA migration reads 0)\n",
               g_pci.empty() ? "?" : g_pci.c_str());
  long long first_sum = -1, last_sum = -1;
  for (int i = 0; i < 3; ++i) {
    if (i > 0)
      std::this_thread::sleep_for(std::chrono::seconds(5));
    long long busy = -1;
    if (busy_path.empty() || !read_ll(busy_path, busy))
      busy = -1;
    std::fprintf(f, "t=%ds gpu_busy_percent=%lld", i * 5, busy);
    long long sum = 0;
    if (DIR* d = opendir(kfd.c_str())) {
      while (dirent* e = readdir(d)) {
        if (std::strncmp(e->d_name, "counters_", 9) != 0)
          continue;
        const std::string dir = kfd + "/" + e->d_name;
        long long fl = 0, pi = 0, po = 0;
        if (!read_ll(dir + "/faults", fl) || !read_ll(dir + "/page_in", pi) ||
            !read_ll(dir + "/page_out", po))
          continue;
        if (fl == 0 && pi == 0 && po == 0)
          continue;
        std::fprintf(f, " %s: faults=%lld page_in=%lld page_out=%lld",
                     e->d_name, fl, pi, po);
        sum += fl + pi + po;
      }
      closedir(d);
    }
    std::fprintf(f, "\n");
    std::fflush(f);
    if (i == 0)
      first_sum = sum;
    last_sum = sum;
  }
  std::fprintf(f, "kfd counters over 10 s: %s\n",
               last_sum > first_sum ? "MOVING (pages still migrating)"
                                    : "FLAT (no migration activity)");
  std::fclose(f);
}
#endif

// Write everything worth knowing about a wedged step to
// <results_dir>/stall_diag/<step>-pid<pid>/. Runs on the watchdog thread while
// the main thread is still blocked in the HIP call.
//   summary.txt          step, pid, time, KFD counter totals
//   progress.txt         KFD counters and gpu_busy_percent sampled 3x, 5 s
//                        apart, ending in MOVING or FLAT
//   kfd_counters.txt     every file under /sys/class/kfd/kfd/proc/<pid>
//   proc_status.txt      /proc/<pid>/status
//   threads.txt          per thread: comm, stat (run state), wchan, syscall and
//                        kernel stack (the stack needs root)
//   dmesg.txt            last 1000 kernel log lines
//   amd_smi_process.txt  amd-smi process for the test GPU only
void capture_stall_diagnostics(const std::string& label, int stall_sec) {
#if defined(_WIN32)
  (void)label;
  (void)stall_sec;
#else
  const long pid = static_cast<long>(getpid());
  const std::string root = g_results_dir + "/stall_diag/" + path_safe(label) +
                           "-pid" + std::to_string(pid);
  if (!mkdir_p(root)) {
    std::fprintf(stderr, "stall diagnostics: cannot create %s (errno=%d)\n",
                 root.c_str(), errno);
    return;
  }
  std::fprintf(stderr, "stall diagnostics: writing to %s\n", root.c_str());
  std::fflush(stderr);
  const std::string proc = "/proc/" + std::to_string(pid);

  // In-process reads first: they are the cheapest and the most likely to work.
  if (FILE* f = std::fopen((root + "/summary.txt").c_str(), "w")) {
    std::fprintf(f, "step: %s\npid: %ld\nstall_sec: %d\nunix_time: %lld\n",
                 label.c_str(), pid, stall_sec,
                 static_cast<long long>(std::time(nullptr)));
    const KfdCounters c = read_kfd_counters();
    if (c.ok)
      std::fprintf(f, "kfd totals: faults=%lld page_in=%lld page_out=%lld\n",
                   c.faults, c.page_in, c.page_out);
    else
      std::fprintf(f, "kfd totals: unreadable\n");
    std::fclose(f);
  }
  write_progress_samples(root + "/progress.txt", pid);
  if (FILE* f = std::fopen((root + "/kfd_counters.txt").c_str(), "w")) {
    dump_tree(f, "/sys/class/kfd/kfd/proc/" + std::to_string(pid), 3);
    std::fclose(f);
  }
  if (FILE* f = std::fopen((root + "/proc_status.txt").c_str(), "w")) {
    append_file(f, proc + "/status");
    std::fclose(f);
  }
  if (FILE* f = std::fopen((root + "/threads.txt").c_str(), "w")) {
    DIR* d = opendir((proc + "/task").c_str());
    if (!d) {
      std::fprintf(f, "cannot open %s/task (errno=%d)\n", proc.c_str(), errno);
    } else {
      std::vector<std::string> tids;
      while (dirent* e = readdir(d)) {
        if (e->d_name[0] != '.')
          tids.emplace_back(e->d_name);
      }
      closedir(d);
      std::sort(tids.begin(), tids.end());
      for (const std::string& tid : tids) {
        const std::string t = proc + "/task/" + tid;
        std::fprintf(f, "==== tid %s ====\n", tid.c_str());
        append_file(f, t + "/comm");
        append_file(f, t + "/stat");
        append_file(f, t + "/wchan");
        append_file(f, t + "/syscall");
        append_file(f, t + "/stack");
      }
    }
    std::fclose(f);
  }

  // External tools last, each bounded by `timeout`.
  run_to_file(root + "/dmesg.txt", 20, {"sh", "-c", "dmesg | tail -n 1000"});
  // The process has a context on every GPU, so the full listing shows an
  // entry per GPU; only the test GPU's entry says anything about the stall.
  // Fall back to the full listing if this amd-smi rejects a BDF for -g.
  if (g_pci.empty())
    run_to_file(root + "/amd_smi_process.txt", 30, {"amd-smi", "process"});
  else
    run_to_file(root + "/amd_smi_process.txt", 30,
                {"sh", "-c",
                 "echo 'test GPU pci=" + g_pci + "'; amd-smi process -g " +
                     g_pci + " || amd-smi process"});
#endif
}

// Run a HIP call that may block forever on a wedged migration path.
// The call stays on this thread. A side thread only enforces the deadline,
// captures diagnostics, and _exit()s. Launching the kernel from a worker
// deadlocked the HIP runtime on MI325X: prefetch returned, then fill never
// completed, including a 256 MiB chunk. hipSetDevice is per-thread, so the
// caller must already have set the device on this thread.
int sync_with_stall(int stall_sec, const char* label,
                    const std::function<hipError_t()>& work) {
  if (stall_sec <= 0) {
    hipError_t st = work();
    if (st != hipSuccess) {
      std::fprintf(stderr, "FAIL: %s: %s\n", label, hipGetErrorString(st));
      return kExitFail;
    }
    return kExitPass;
  }

  // 0 = running, 1 = work() returned in time, 2 = the deadline passed first.
  // Whoever moves it off 0 owns the outcome, so a step that finishes while
  // diagnostics are being written cannot turn a stall into a pass.
  auto state = std::make_shared<std::atomic<int>>(0);
  std::string label_copy(label);
  std::thread([state, stall_sec, label_copy]() {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(stall_sec);
    while (state->load(std::memory_order_acquire) == 0) {
      if (std::chrono::steady_clock::now() >= deadline) {
        int expected = 0;
        if (!state->compare_exchange_strong(expected, 2))
          return;  // work() finished at the last moment
        std::fprintf(stderr,
                     "FAIL: %s stalled for %d s with no completion "
                     "(wedged migration or idle GPU wait)\n",
                     label_copy.c_str(), stall_sec);
        std::fflush(stdout);
        std::fflush(stderr);
        // The HIP call is still blocked on this process's main thread.
        // Whatever happens below, the process must end: a second thread
        // exits after 90 s even if a diagnostic read itself hangs.
        std::thread([]() {
          std::this_thread::sleep_for(std::chrono::seconds(90));
          _exit(kExitFail);
        }).detach();
        capture_stall_diagnostics(label_copy, stall_sec);
        std::fflush(stderr);
        _exit(kExitFail);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
  }).detach();

  const auto t0 = std::chrono::steady_clock::now();
  hipError_t st = work();
  {
    int expected = 0;
    if (!state->compare_exchange_strong(expected, 1)) {
      // The deadline already passed and diagnostics are being written. The
      // watchdog ends the process; do not run any further GPU work meanwhile.
      for (;;)
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
  }
  const double sec = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
  if (st != hipSuccess) {
    std::fprintf(stderr, "FAIL: %s: %s (after %.1f s)\n", label,
                 hipGetErrorString(st), sec);
    return kExitFail;
  }
  std::printf("  %s done in %.1f s\n", label, sec);
  std::fflush(stdout);
  return kExitPass;
}

// How a buffer is walked on the GPU.
struct Walk {
  int device = 0;
  size_t chunk_bytes = 4ull << 30;
  int stall_sec = 300;
  bool prefetch = true;
  size_t stride_elems = 1;   // 1 = every element
  bool fill = true;          // false = verify data that is already there
  bool reverify = true;      // re-read every chunk after the whole buffer
  Evidence evidence = Evidence::None;
};

Walk make_walk(const Options& opt, int device) {
  Walk w;
  w.device = device;
  w.chunk_bytes = opt.chunk_bytes;
  w.stall_sec = opt.stall_sec;
  w.prefetch = opt.prefetch_chunks;
  return w;
}

Evidence oversub_evidence(bool prefetch) {
  return prefetch ? Evidence::Eviction : Evidence::Faults;
}

size_t normalize_chunk(size_t chunk_bytes) {
  if (chunk_bytes < kMinChunkBytes)
    chunk_bytes = kMinChunkBytes;
  return (chunk_bytes / sizeof(uint32_t)) * sizeof(uint32_t);
}

// Walk the buffer chunk by chunk. With fill, pass 1 writes and checks each
// chunk; pass 2 re-reads every chunk after the whole buffer has been written,
// so early chunks that were evicted must page back in intact. Without fill,
// one pass checks data written earlier (possibly by another device or the
// CPU). Every step runs under the stall watchdog.
int gpu_walk(uint32_t* p, size_t nbytes, uint32_t seed, const Walk& w,
             const char* tag) {
  const size_t chunk_bytes = normalize_chunk(w.chunk_bytes);
  const size_t nchunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
  const KfdCounters before = read_kfd_counters();

  unsigned* d_err = nullptr;
  HIP_OR_FAIL(hipMalloc(&d_err, sizeof(unsigned)));

  const int npasses = (w.fill && w.reverify) ? 2 : 1;
  for (int pass = 0; pass < npasses; ++pass) {
    const bool do_fill = w.fill && pass == 0;
    const char* phase = do_fill ? "fill" : (w.fill ? "reverify" : "verify");
    size_t off = 0;
    for (size_t idx = 0; off < nbytes; ++idx) {
      const size_t this_bytes =
          (chunk_bytes < nbytes - off) ? chunk_bytes : (nbytes - off);
      const size_t this_n = this_bytes / sizeof(uint32_t);
      const size_t base = off / sizeof(uint32_t);
      uint32_t* chunk = reinterpret_cast<uint32_t*>(
          reinterpret_cast<char*>(p) + off);

      std::printf("  [%s] %s chunk %zu/%zu off=%zu MiB size=%zu MiB\n", tag,
                  phase, idx + 1, nchunks, off >> 20, this_bytes >> 20);
      std::fflush(stdout);

      char label[160];
      int rc = kExitPass;
      if (w.prefetch) {
        std::snprintf(label, sizeof(label), "[%s] %s prefetch chunk %zu", tag,
                      phase, idx);
        rc = sync_with_stall(w.stall_sec, label, [&]() {
          hipError_t st =
              hipMemPrefetchAsync(chunk, this_bytes, w.device, nullptr);
          if (st != hipSuccess)
            return st;
          return hipDeviceSynchronize();
        });
        if (rc != kExitPass) {
          (void)hipFree(d_err);
          return rc;
        }
      }

      const size_t items = w.stride_elems > 1
                               ? (this_n + w.stride_elems - 1) / w.stride_elems
                               : this_n;
      dim3 grid, block;
      launch_dims(items, grid, block);

      if (do_fill) {
        std::snprintf(label, sizeof(label), "[%s] fill chunk %zu", tag, idx);
        rc = sync_with_stall(w.stall_sec, label, [&]() {
          if (w.stride_elems > 1)
            fill_u32_strided<<<grid, block>>>(chunk, this_n, base,
                                              w.stride_elems, seed);
          else
            fill_u32<<<grid, block>>>(chunk, this_n, base, seed);
          hipError_t st = hipGetLastError();
          if (st != hipSuccess)
            return st;
          return hipDeviceSynchronize();
        });
        if (rc != kExitPass) {
          (void)hipFree(d_err);
          return rc;
        }
      }

      HIP_OR_FAIL(hipMemset(d_err, 0, sizeof(unsigned)));
      std::snprintf(label, sizeof(label), "[%s] %s verify chunk %zu", tag,
                    phase, idx);
      rc = sync_with_stall(w.stall_sec, label, [&]() {
        if (w.stride_elems > 1)
          verify_u32_strided<<<grid, block>>>(chunk, this_n, base,
                                              w.stride_elems, seed, d_err);
        else
          verify_u32<<<grid, block>>>(chunk, this_n, base, seed, d_err);
        hipError_t st = hipGetLastError();
        if (st != hipSuccess)
          return st;
        return hipDeviceSynchronize();
      });
      if (rc != kExitPass) {
        (void)hipFree(d_err);
        return rc;
      }

      unsigned err = 0;
      HIP_OR_FAIL(
          hipMemcpy(&err, d_err, sizeof(unsigned), hipMemcpyDeviceToHost));
      if (err != 0) {
        std::fprintf(stderr,
                     "FAIL: [%s] %s mismatches=%u seed=%u chunk=%zu "
                     "elems=%zu\n",
                     tag, phase, err, seed, idx, this_n);
        (void)hipFree(d_err);
        return kExitFail;
      }
      off += this_bytes;
    }
  }

  HIP_OR_FAIL(hipFree(d_err));
  const KfdCounters after = read_kfd_counters();
  return check_evidence(w.evidence, before, after, tag);
}

template <class F>
void cpu_parallel_for(size_t n, F f) {
  unsigned nt = std::thread::hardware_concurrency();
  nt = std::max(1u, std::min(nt, 16u));
  const size_t per = (n + nt - 1) / nt;
  std::vector<std::thread> ts;
  for (unsigned t = 0; t < nt; ++t) {
    const size_t lo = t * per;
    const size_t hi = std::min(n, lo + per);
    if (lo >= hi)
      break;
    ts.emplace_back([=]() { f(lo, hi); });
  }
  for (auto& t : ts)
    t.join();
}

void cpu_fill(uint32_t* p, size_t n, uint32_t seed) {
  cpu_parallel_for(n, [=](size_t lo, size_t hi) {
    for (size_t i = lo; i < hi; ++i)
      p[i] = pattern_at(i, seed);
  });
}

size_t cpu_verify(const uint32_t* p, size_t n, uint32_t seed) {
  std::atomic<size_t> bad{0};
  cpu_parallel_for(n, [&bad, p, seed](size_t lo, size_t hi) {
    size_t local = 0;
    for (size_t i = lo; i < hi; ++i)
      local += (p[i] != pattern_at(i, seed)) ? 1 : 0;
    bad.fetch_add(local, std::memory_order_relaxed);
  });
  return bad.load();
}

void print_sizes(size_t total_b, size_t free_b, size_t ram_avail) {
  std::printf("VRAM total=%zu MiB free=%zu MiB host_avail=%zu MiB\n",
              total_b >> 20, free_b >> 20, ram_avail >> 20);
  std::fflush(stdout);
}

int run_touch_once(const Options& opt, size_t bytes, const char* tag) {
  HIP_OR_SETUP(hipSetDevice(opt.device));
  std::printf("[%s] alloc hipMallocManaged %zu MiB (%.2f GiB) "
              "chunk=%zu MiB stall_sec=%d prefetch=%d\n",
              tag, bytes >> 20, static_cast<double>(bytes) / (1ull << 30),
              normalize_chunk(opt.chunk_bytes) >> 20, opt.stall_sec,
              opt.prefetch_chunks ? 1 : 0);
  std::fflush(stdout);

  uint32_t* p = nullptr;
  hipError_t st = hipMallocManaged(reinterpret_cast<void**>(&p), bytes,
                                   hipMemAttachGlobal);
  if (st != hipSuccess) {
    std::fprintf(stderr, "SETUP: hipMallocManaged(%zu) failed: %s\n", bytes,
                 hipGetErrorString(st));
    return kExitSetup;
  }

  Walk w = make_walk(opt, opt.device);
  w.evidence = oversub_evidence(w.prefetch);
  int rc = gpu_walk(p, bytes, opt.seed, w, tag);
  HIP_OR_FAIL(hipFree(p));
  if (rc == kExitPass)
    std::printf("[%s] PASS checksum ok after reverify\n", tag);
  return rc;
}

int run_touch(const Options& opt) {
  int gate = require_fault_platform(opt.device, /*require_xnack1=*/true);
  if (gate != kExitPass)
    return gate;
  HIP_OR_SETUP(hipSetDevice(opt.device));

  size_t free_b = 0, total_b = 0;
  HIP_OR_SETUP(hipMemGetInfo(&free_b, &total_b));
  const size_t ram_avail = host_ram_for_sizing();
  print_sizes(total_b, free_b, ram_avail);

  int ran = 0;
  int skipped = 0;
  for (double f : opt.factors) {
    size_t bytes = 0;
    if (!factor_fits(f, total_b, ram_avail, bytes)) {
      std::printf("skip factor=%.2f (host RAM or sizing)\n", f);
      ++skipped;
      continue;
    }
    char tag[64];
    std::snprintf(tag, sizeof(tag), "touch_k%.2f", f);
    int rc = run_touch_once(opt, bytes, tag);
    if (rc != kExitPass)
      return rc;
    ++ran;
  }
  if (ran == 0) {
    std::fprintf(stderr, "SETUP: no oversubscription factor fit this host\n");
    return kExitSetup;
  }
  std::printf("VERDICT: PASS touch factors_run=%d factors_skipped=%d\n", ran,
              skipped);
  return kExitPass;
}

int run_xnack0(const Options& opt) {
  // HSA_XNACK must already be 0 before HIP init (the caller sets it).
  int gate = require_fault_platform(opt.device, /*require_xnack1=*/false);
  if (gate != kExitPass)
    return gate;
  HIP_OR_SETUP(hipSetDevice(opt.device));

  size_t free_b = 0, total_b = 0;
  HIP_OR_SETUP(hipMemGetInfo(&free_b, &total_b));
  const size_t ram_avail = host_ram_for_sizing();
  print_sizes(total_b, free_b, ram_avail);

  size_t bytes = 0;
  if (!factor_fits(1.25, total_b, ram_avail, bytes)) {
    std::fprintf(stderr, "SETUP: 1.25x does not fit host RAM\n");
    return kExitSetup;
  }

  uint32_t* p = nullptr;
  hipError_t st = hipMallocManaged(reinterpret_cast<void**>(&p), bytes,
                                   hipMemAttachGlobal);
  if (st == hipErrorOutOfMemory) {
    // Refusing a >VRAM managed allocation up front is the documented clean
    // XNACK-off outcome.
    std::printf("VERDICT: PASS xnack0 clean_alloc_refusal=%s\n",
                hipGetErrorString(st));
    return kExitPass;
  }
  if (st != hipSuccess) {
    std::fprintf(stderr, "FAIL: xnack0 hipMallocManaged(%zu) returned %s\n",
                 bytes, hipGetErrorString(st));
    return kExitFail;
  }

  // Prefetch does not load a kernel, so it succeeds even when this binary has
  // no xnack- code object. One element proves the image matches xnack- before
  // the full walk. A mismatch is a build gap, not an XNACK-off failure.
  fill_u32<<<1, 1>>>(p, 1, 0, opt.seed);
  hipError_t probe = hipGetLastError();
  if (probe != hipSuccess) {
    (void)hipFree(p);
    const char* msg = hipGetErrorString(probe);
    if (msg && std::strstr(msg, "kernel image is invalid")) {
      std::fprintf(stderr,
                   "SETUP: xnack0 has no code object for this xnack- device. "
                   "Rebuild with both offload arches (gfx942:xnack+ and "
                   "gfx942:xnack-).\n");
      return kExitSetup;
    }
    std::fprintf(stderr, "FAIL: xnack0 probe launch: %s\n", msg);
    return kExitFail;
  }
  probe = hipDeviceSynchronize();
  if (probe != hipSuccess) {
    (void)hipFree(p);
    std::fprintf(stderr, "FAIL: xnack0 probe sync: %s\n",
                 hipGetErrorString(probe));
    return kExitFail;
  }

  // Once the allocation is granted, the whole buffer must read back correctly
  // and the buffer must really have gone past VRAM. A correct checksum on a
  // buffer that never left VRAM says nothing about XNACK-off oversubscription,
  // so a prefetched walk needs page_out to increase, like every other
  // oversubscribed subtest. Unreadable counters are exit 2 in both directions:
  // neither "page_out rose" nor "no recoverable fault was taken" can be shown.
  const KfdCounters before = read_kfd_counters();
  if (!before.ok) {
    (void)hipFree(p);
    std::fprintf(stderr,
                 "SETUP: xnack0 KFD counters unreadable under "
                 "/sys/class/kfd/kfd/proc/%ld; cannot show eviction or the "
                 "absence of page faults (in Docker, run with --pid=host)\n",
                 static_cast<long>(getpid()));
    return kExitSetup;
  }
  Walk w = make_walk(opt, opt.device);
  w.evidence = w.prefetch ? Evidence::Eviction : Evidence::None;
  int rc = gpu_walk(p, bytes, opt.seed, w, "xnack0");
  (void)hipFree(p);
  if (rc != kExitPass)
    return rc;
  const KfdCounters after = read_kfd_counters();
  if (!after.ok) {
    std::fprintf(stderr,
                 "SETUP: xnack0 KFD counters became unreadable during the "
                 "run\n");
    return kExitSetup;
  }
  if (after.faults > before.faults) {
    std::fprintf(stderr,
                 "SETUP: xnack0 recorded %lld recoverable page faults; XNACK "
                 "was not actually off\n",
                 after.faults - before.faults);
    return kExitSetup;
  }
  std::printf("VERDICT: PASS xnack0 completed_with_correct_checksum bytes=%zu "
              "MiB faults_delta=%lld page_out_delta=%lld\n",
              bytes >> 20, after.faults - before.faults,
              after.page_out - before.page_out);
  return kExitPass;
}

// writers: CPU and GPU write the same pages while the buffer is oversubscribed.
//
// The buffer is the full 1.25x VRAM, walked chunk by chunk like every other
// subtest. For each chunk a CPU thread writes a mark into the first word of
// every page while the GPU prefetches and fills that same chunk, so pages are
// pulled in both directions during the overlap while earlier chunks are being
// evicted to make room. With the CPU stopped, the chunk is then checked:
//   - every word except a page-head word must hold this round's GPU value;
//     a page-head word may instead hold the CPU mark. Lost or torn writes
//     show up as neither.
// After the last round every chunk is read once more, after the whole buffer
// has been written, so evicted chunks must page back in intact.
//
// A pass also needs evidence that the overlap really happened:
//   - the CPU wrote pages while the GPU fill kernel was running;
//   - at least one CPU mark was found in the data, so the CPU writes landed
//     (the check accepts a mark, it must also have seen one);
//   - the KFD counters moved inside the overlap windows (prefetch + fill with
//     the CPU writer running): page_out with prefetch, faults without. Only
//     those windows are measured, not the later re-read.
// Each chunk step is bounded by --stall-sec, so a wedged migration fails
// instead of hanging.
int run_writers(const Options& opt) {
  int gate = require_fault_platform(opt.device, true);
  if (gate != kExitPass)
    return gate;
  HIP_OR_SETUP(hipSetDevice(opt.device));

  size_t free_b = 0, total_b = 0;
  HIP_OR_SETUP(hipMemGetInfo(&free_b, &total_b));
  const size_t ram_avail = host_ram_for_sizing();
  print_sizes(total_b, free_b, ram_avail);
  size_t bytes = 0;
  if (!factor_fits(1.25, total_b, ram_avail, bytes)) {
    std::fprintf(stderr, "SETUP: 1.25x does not fit host RAM\n");
    return kExitSetup;
  }

  uint32_t* p = nullptr;
  HIP_OR_SETUP(hipMallocManaged(reinterpret_cast<void**>(&p), bytes,
                                hipMemAttachGlobal));

  unsigned* d_cnt = nullptr;  // [0] = bad words, [1] = CPU marks seen
  if (hipMalloc(&d_cnt, 2 * sizeof(unsigned)) != hipSuccess) {
    (void)hipFree(p);
    std::fprintf(stderr, "FAIL: hipMalloc of the writers counters failed\n");
    return kExitFail;
  }
  auto finish = [&](int rc) -> int {
    (void)hipFree(d_cnt);
    (void)hipFree(p);
    return rc;
  };

  const size_t chunk_bytes = normalize_chunk(opt.chunk_bytes);
  const size_t nchunks = (bytes + chunk_bytes - 1) / chunk_bytes;
  const size_t mark_stride = kPageBytes / sizeof(uint32_t);
  // Two full rounds: the second overwrites the first round's marks and runs
  // against a buffer whose early chunks are already evicted.
  const int rounds = 2;

  auto chunk_ptr = [&](size_t idx) {
    return reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(p) +
                                       idx * chunk_bytes);
  };
  auto chunk_len = [&](size_t idx) {
    return std::min(chunk_bytes, bytes - idx * chunk_bytes);
  };
  auto chunk_base = [&](size_t idx) {
    return (idx * chunk_bytes) / sizeof(uint32_t);
  };

  auto prefetch_chunk = [&](size_t idx, const char* phase) -> int {
    if (!opt.prefetch_chunks)
      return kExitPass;
    char label[96];
    std::snprintf(label, sizeof(label), "[writers] %s prefetch chunk %zu",
                  phase, idx);
    return sync_with_stall(opt.stall_sec, label, [&]() {
      hipError_t st = hipMemPrefetchAsync(chunk_ptr(idx), chunk_len(idx),
                                          opt.device, nullptr);
      if (st != hipSuccess)
        return st;
      return hipDeviceSynchronize();
    });
  };

  unsigned long long marks_seen = 0;
  auto verify_chunk = [&](size_t idx, uint32_t seed, const char* phase) -> int {
    uint32_t* chunk = chunk_ptr(idx);
    const size_t n = chunk_len(idx) / sizeof(uint32_t);
    const size_t base = chunk_base(idx);
    dim3 grid, block;
    launch_dims(n, grid, block);
    if (hipMemset(d_cnt, 0, 2 * sizeof(unsigned)) != hipSuccess) {
      std::fprintf(stderr, "FAIL: [writers] hipMemset of the counters failed\n");
      return kExitFail;
    }
    char label[96];
    std::snprintf(label, sizeof(label), "[writers] %s verify chunk %zu", phase,
                  idx);
    int rc = sync_with_stall(opt.stall_sec, label, [&]() {
      verify_u32_or_cpu_mark<<<grid, block>>>(chunk, n, base, seed,
                                              mark_stride, d_cnt, d_cnt + 1);
      hipError_t st = hipGetLastError();
      if (st != hipSuccess)
        return st;
      return hipDeviceSynchronize();
    });
    if (rc != kExitPass)
      return rc;
    unsigned res[2] = {0, 0};
    if (hipMemcpy(res, d_cnt, sizeof(res), hipMemcpyDeviceToHost) !=
        hipSuccess) {
      std::fprintf(stderr, "FAIL: [writers] copy of the counters failed\n");
      return kExitFail;
    }
    if (res[0] != 0) {
      std::fprintf(stderr,
                   "FAIL: [writers] %s chunk %zu: %u words are neither the "
                   "GPU value nor the CPU mark (lost or torn writes) "
                   "seed=%u\n",
                   phase, idx, res[0], seed);
      return kExitFail;
    }
    marks_seen += res[1];
    return kExitPass;
  };

  // One CPU writer per chunk window. It sweeps the page-head words of the
  // chunk the GPU is working on until told to stop; a sweep that has started
  // always finishes. Joining happens under the stall watchdog because a CPU
  // write that faults on a wedged page migration would otherwise block here.
  std::atomic<bool> cpu_stop{false};
  std::atomic<long long> cpu_pages{0};
  std::thread cpu;
  auto start_cpu = [&](size_t idx) {
    cpu_stop.store(false, std::memory_order_release);
    uint32_t* chunk = chunk_ptr(idx);
    const size_t base = chunk_base(idx);
    const size_t n = chunk_len(idx) / sizeof(uint32_t);
    // First element of this chunk whose global index is page aligned.
    const size_t first = (mark_stride - base % mark_stride) % mark_stride;
    cpu = std::thread([&cpu_stop, &cpu_pages, chunk, base, n, first]() {
      do {
        for (size_t i = first; i < n; i += mark_stride) {
          chunk[i] = kCpuMarkBase ^ static_cast<uint32_t>(base + i);
          cpu_pages.fetch_add(1, std::memory_order_relaxed);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      } while (!cpu_stop.load(std::memory_order_acquire));
    });
  };
  auto stop_cpu = [&](const char* label) -> int {
    cpu_stop.store(true, std::memory_order_release);
    return sync_with_stall(opt.stall_sec, label, [&]() {
      if (cpu.joinable())
        cpu.join();
      return hipSuccess;
    });
  };

  // KFD counter movement summed over the overlap windows only.
  long long ov_faults = 0, ov_page_in = 0, ov_page_out = 0;
  bool counters_ok = true;
  long long cpu_pages_during_fill = 0;

  for (int r = 0; r < rounds; ++r) {
    const uint32_t seed = opt.seed + static_cast<uint32_t>(r);
    for (size_t idx = 0; idx < nchunks; ++idx) {
      std::printf("  [writers] round %d/%d overlap chunk %zu/%zu\n", r + 1,
                  rounds, idx + 1, nchunks);
      std::fflush(stdout);
      uint32_t* chunk = chunk_ptr(idx);
      const size_t n = chunk_len(idx) / sizeof(uint32_t);
      const size_t base = chunk_base(idx);
      dim3 grid, block;
      launch_dims(n, grid, block);

      const KfdCounters before = read_kfd_counters();
      start_cpu(idx);
      int rc = prefetch_chunk(idx, "overlap");
      long long pages_at_launch = 0, pages_at_done = 0;
      if (rc == kExitPass) {
        char label[96];
        std::snprintf(label, sizeof(label), "[writers] overlap fill chunk %zu",
                      idx);
        pages_at_launch = cpu_pages.load(std::memory_order_relaxed);
        rc = sync_with_stall(opt.stall_sec, label, [&]() {
          fill_u32<<<grid, block>>>(chunk, n, base, seed);
          hipError_t st = hipGetLastError();
          if (st != hipSuccess)
            return st;
          return hipDeviceSynchronize();
        });
        pages_at_done = cpu_pages.load(std::memory_order_relaxed);
      }
      char jlabel[96];
      std::snprintf(jlabel, sizeof(jlabel), "[writers] join cpu writer chunk %zu",
                    idx);
      const int src = stop_cpu(jlabel);
      if (rc != kExitPass)
        return finish(rc);
      if (src != kExitPass)
        return finish(src);

      const KfdCounters after = read_kfd_counters();
      if (before.ok && after.ok) {
        ov_faults += after.faults - before.faults;
        ov_page_in += after.page_in - before.page_in;
        ov_page_out += after.page_out - before.page_out;
      } else {
        counters_ok = false;
      }
      cpu_pages_during_fill += pages_at_done - pages_at_launch;

      rc = verify_chunk(idx, seed, "overlap");
      if (rc != kExitPass)
        return finish(rc);
    }
  }

  // The whole buffer has now been written, so the early chunks were evicted.
  // Read every chunk once more with the CPU idle.
  const uint32_t last_seed = opt.seed + static_cast<uint32_t>(rounds - 1);
  for (size_t idx = 0; idx < nchunks; ++idx) {
    std::printf("  [writers] reverify chunk %zu/%zu\n", idx + 1, nchunks);
    std::fflush(stdout);
    int rc = prefetch_chunk(idx, "reverify");
    if (rc == kExitPass)
      rc = verify_chunk(idx, last_seed, "reverify");
    if (rc != kExitPass)
      return finish(rc);
  }

  std::printf("writers overlap: rounds=%d chunks=%zu cpu_pages_during_gpu_fill="
              "%lld cpu_marks_seen=%llu\n",
              rounds, nchunks, cpu_pages_during_fill, marks_seen);
  std::fflush(stdout);
  if (cpu_pages_during_fill < 1) {
    std::fprintf(stderr,
                 "SETUP: the CPU wrote no page while a GPU fill kernel was "
                 "running; the overlap was not exercised\n");
    return finish(kExitSetup);
  }
  if (marks_seen == 0) {
    std::fprintf(stderr,
                 "SETUP: no CPU mark was found in the data; the CPU writes "
                 "never landed on the pages the GPU wrote\n");
    return finish(kExitSetup);
  }
  KfdCounters ov_before, ov_after;
  ov_before.ok = ov_after.ok = counters_ok;
  ov_after.faults = ov_faults;
  ov_after.page_in = ov_page_in;
  ov_after.page_out = ov_page_out;
  const int erc = check_evidence(oversub_evidence(opt.prefetch_chunks),
                                 ov_before, ov_after, "writers_overlap");
  if (erc == kExitPass)
    std::printf("VERDICT: PASS writers rounds=%d cpu_pages=%lld "
                "cpu_marks=%llu\n",
                rounds, cpu_pages_during_fill, marks_seen);
  return finish(erc);
}

int run_sysalloc(const Options& opt) {
#if defined(_WIN32)
  std::fprintf(stderr, "SETUP: sysalloc is Linux-only (malloc/mmap HMM path)\n");
  return kExitSetup;
#else
  int gate = require_fault_platform(opt.device, true);
  if (gate != kExitPass)
    return gate;
  HIP_OR_SETUP(hipSetDevice(opt.device));

  size_t free_b = 0, total_b = 0;
  HIP_OR_SETUP(hipMemGetInfo(&free_b, &total_b));
  const size_t ram_avail = host_ram_for_sizing();
  print_sizes(total_b, free_b, ram_avail);
  size_t bytes = 0;
  if (!factor_fits(1.25, total_b, ram_avail, bytes)) {
    std::fprintf(stderr, "SETUP: 1.25x does not fit host RAM\n");
    return kExitSetup;
  }
  const size_t n = bytes / sizeof(uint32_t);

  // Both directions: the GPU must read what the CPU wrote, and the CPU must
  // read what the GPU wrote. No prefetch; the GPU reaches system memory
  // through HMM page faults, and the KFD fault counter must show it.
  auto check_host_ptr = [&](void* raw, const char* tag) -> int {
    auto* p = reinterpret_cast<uint32_t*>(raw);
    const KfdCounters before = read_kfd_counters();

    char cpu_label[96];
    std::snprintf(cpu_label, sizeof(cpu_label), "[%s] cpu fill %zu MiB", tag,
                  bytes >> 20);
    int crc = sync_with_stall(opt.stall_sec, cpu_label, [&]() {
      cpu_fill(p, n, opt.seed);
      return hipSuccess;
    });
    if (crc != kExitPass)
      return crc;

    Walk w = make_walk(opt, opt.device);
    w.prefetch = false;
    w.fill = false;
    char sub[64];
    std::snprintf(sub, sizeof(sub), "%s_gpu_reads_cpu", tag);
    int rc = gpu_walk(p, bytes, opt.seed, w, sub);
    if (rc != kExitPass)
      return rc;

    w.fill = true;
    std::snprintf(sub, sizeof(sub), "%s_gpu_write", tag);
    rc = gpu_walk(p, bytes, opt.seed + 1u, w, sub);
    if (rc != kExitPass)
      return rc;

    // Pages the GPU wrote may sit in VRAM; reading them faults them back.
    size_t bad = 0;
    std::snprintf(cpu_label, sizeof(cpu_label), "[%s] cpu verify of GPU writes",
                  tag);
    crc = sync_with_stall(opt.stall_sec, cpu_label, [&]() {
      bad = cpu_verify(p, n, opt.seed + 1u);
      return hipSuccess;
    });
    if (crc != kExitPass)
      return crc;
    if (bad != 0) {
      std::fprintf(stderr, "FAIL: [%s] CPU read %zu wrong words after GPU "
                   "writes\n", tag, bad);
      return kExitFail;
    }
    const KfdCounters after = read_kfd_counters();
    rc = check_evidence(Evidence::Faults, before, after, tag);
    if (rc != kExitPass)
      return rc;
    std::printf("[%s] PASS\n", tag);
    return kExitPass;
  };

  void* mall = std::malloc(bytes);
  if (!mall) {
    std::fprintf(stderr, "SETUP: malloc(%zu) failed\n", bytes);
    return kExitSetup;
  }
  int rc = check_host_ptr(mall, "sysalloc_malloc");
  std::free(mall);
  if (rc != kExitPass)
    return rc;

  void* mm = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (mm == MAP_FAILED) {
    std::fprintf(stderr, "SETUP: mmap(%zu) failed\n", bytes);
    return kExitSetup;
  }
  rc = check_host_ptr(mm, "sysalloc_mmap");
  munmap(mm, bytes);
  if (rc == kExitPass)
    std::printf("VERDICT: PASS sysalloc\n");
  return rc;
#endif
}

int run_sparse(const Options& opt) {
  int gate = require_fault_platform(opt.device, true);
  if (gate != kExitPass)
    return gate;
  HIP_OR_SETUP(hipSetDevice(opt.device));

  size_t free_b = 0, total_b = 0;
  HIP_OR_SETUP(hipMemGetInfo(&free_b, &total_b));
  const size_t ram_avail = host_ram_for_sizing();
  print_sizes(total_b, free_b, ram_avail);
  size_t bytes = 0;
  if (!factor_fits(1.25, total_b, ram_avail, bytes)) {
    std::fprintf(stderr, "SETUP: 1.25x does not fit host RAM\n");
    return kExitSetup;
  }

  uint32_t* p = nullptr;
  HIP_OR_SETUP(hipMallocManaged(reinterpret_cast<void**>(&p), bytes,
                                hipMemAttachGlobal));

  // Sparse stays on the fault-driven path (no prefetch): one word per
  // stride, stride a little over one page. That is the sparse case.
  Walk w = make_walk(opt, opt.device);
  w.prefetch = false;
  w.stride_elems = (kPageBytes / sizeof(uint32_t)) + 1;
  w.evidence = Evidence::Faults;
  int rc = gpu_walk(p, bytes, opt.seed, w, "sparse");
  (void)hipFree(p);
  if (rc == kExitPass)
    std::printf("VERDICT: PASS sparse stride_elems=%zu\n", w.stride_elems);
  return rc;
}

int run_prefetch(const Options& opt) {
  int gate = require_fault_platform(opt.device, true);
  if (gate != kExitPass)
    return gate;
  HIP_OR_SETUP(hipSetDevice(opt.device));

  size_t free_b = 0, total_b = 0;
  HIP_OR_SETUP(hipMemGetInfo(&free_b, &total_b));
  const size_t ram_avail = host_ram_for_sizing();
  print_sizes(total_b, free_b, ram_avail);
  size_t bytes = 0;
  if (!factor_fits(1.25, total_b, ram_avail, bytes)) {
    std::fprintf(stderr, "SETUP: 1.25x does not fit host RAM\n");
    return kExitSetup;
  }

  uint32_t* p = nullptr;
  HIP_OR_SETUP(hipMallocManaged(reinterpret_cast<void**>(&p), bytes,
                                hipMemAttachGlobal));
  hipStream_t s_pref = nullptr;
  hipStream_t s_compute = nullptr;
  unsigned* d_err = nullptr;
  auto cleanup = [&]() {
    if (d_err)
      (void)hipFree(d_err);
    if (s_pref)
      (void)hipStreamDestroy(s_pref);
    if (s_compute)
      (void)hipStreamDestroy(s_compute);
    (void)hipFree(p);
  };
  if (hipStreamCreate(&s_pref) != hipSuccess ||
      hipStreamCreate(&s_compute) != hipSuccess ||
      hipMalloc(&d_err, sizeof(unsigned)) != hipSuccess) {
    cleanup();
    std::fprintf(stderr, "SETUP: stream or counter allocation failed\n");
    return kExitSetup;
  }

  // The whole 1.25x buffer, chunk by chunk: while the compute stream works on
  // chunk k, the prefetch stream migrates chunk k+1. Pass 2 re-reads every
  // chunk with the same overlap, after early chunks have been evicted.
  const size_t chunk_bytes = normalize_chunk(opt.chunk_bytes);
  const size_t nchunks = (bytes + chunk_bytes - 1) / chunk_bytes;
  auto chunk_ptr = [&](size_t idx) {
    return reinterpret_cast<uint32_t*>(reinterpret_cast<char*>(p) +
                                       idx * chunk_bytes);
  };
  auto chunk_len = [&](size_t idx) {
    const size_t off = idx * chunk_bytes;
    return std::min(chunk_bytes, bytes - off);
  };

  const KfdCounters before = read_kfd_counters();
  for (int pass = 0; pass < 2; ++pass) {
    const char* phase = pass == 0 ? "fill" : "reverify";
    // hipMemPrefetchAsync can itself block while the driver evicts, so even
    // the first prefetch of a pass runs under the watchdog.
    hipError_t pst = hipSuccess;
    char first_label[64];
    std::snprintf(first_label, sizeof(first_label),
                  "[prefetch] %s first prefetch", phase);
    int prc = sync_with_stall(opt.stall_sec, first_label, [&]() {
      pst = hipMemPrefetchAsync(chunk_ptr(0), chunk_len(0), opt.device,
                                s_pref);
      return pst;
    });
    if (prc != kExitPass) {
      cleanup();
      if (pst == hipErrorNotSupported) {
        std::fprintf(stderr, "SETUP: hipMemPrefetchAsync not supported\n");
        return kExitSetup;
      }
      return prc;
    }
    for (size_t idx = 0; idx < nchunks; ++idx) {
      uint32_t* chunk = chunk_ptr(idx);
      const size_t this_n = chunk_len(idx) / sizeof(uint32_t);
      const size_t base = (idx * chunk_bytes) / sizeof(uint32_t);
      dim3 grid, block;
      launch_dims(this_n, grid, block);
      std::printf("  [prefetch] %s chunk %zu/%zu\n", phase, idx + 1, nchunks);
      std::fflush(stdout);
      char label[96];
      std::snprintf(label, sizeof(label), "[prefetch] %s overlap chunk %zu",
                    phase, idx);
      int rc = sync_with_stall(opt.stall_sec, label, [&]() {
        hipError_t st = hipStreamSynchronize(s_pref);
        if (st != hipSuccess)
          return st;
        if (idx + 1 < nchunks) {
          st = hipMemPrefetchAsync(chunk_ptr(idx + 1), chunk_len(idx + 1),
                                   opt.device, s_pref);
          if (st != hipSuccess)
            return st;
        }
        if (pass == 0) {
          fill_u32<<<grid, block, 0, s_compute>>>(chunk, this_n, base,
                                                  opt.seed);
          st = hipGetLastError();
          if (st != hipSuccess)
            return st;
        }
        st = hipMemsetAsync(d_err, 0, sizeof(unsigned), s_compute);
        if (st != hipSuccess)
          return st;
        verify_u32<<<grid, block, 0, s_compute>>>(chunk, this_n, base,
                                                  opt.seed, d_err);
        st = hipGetLastError();
        if (st != hipSuccess)
          return st;
        return hipStreamSynchronize(s_compute);
      });
      if (rc != kExitPass) {
        cleanup();
        return rc;
      }
      unsigned err = 0;
      hipError_t cst =
          hipMemcpy(&err, d_err, sizeof(unsigned), hipMemcpyDeviceToHost);
      if (cst != hipSuccess || err != 0) {
        cleanup();
        std::fprintf(stderr, "FAIL: [prefetch] %s chunk %zu mismatches=%u "
                     "(%s)\n", phase, idx, err, hipGetErrorString(cst));
        return kExitFail;
      }
    }
    int src = sync_with_stall(opt.stall_sec, "[prefetch] drain",
                              [&]() { return hipStreamSynchronize(s_pref); });
    if (src != kExitPass) {
      cleanup();
      return src;
    }
  }
  const KfdCounters after = read_kfd_counters();
  cleanup();
  int rc = check_evidence(Evidence::Eviction, before, after, "prefetch");
  if (rc == kExitPass)
    std::printf("VERDICT: PASS prefetch chunks=%zu\n", nchunks);
  return rc;
}

int run_advise(const Options& opt) {
  int gate = require_fault_platform(opt.device, true);
  if (gate != kExitPass)
    return gate;
  HIP_OR_SETUP(hipSetDevice(opt.device));

  size_t free_b = 0, total_b = 0;
  HIP_OR_SETUP(hipMemGetInfo(&free_b, &total_b));
  const size_t ram_avail = host_ram_for_sizing();
  print_sizes(total_b, free_b, ram_avail);

  // The AccessedBy agent must differ from PreferredLocation and must be one
  // ROCm reports back. On the ROCm builds tested, hipMemAdvise accepts hipCpuDeviceId for
  // AccessedBy but never records it (hipMemRangeGetAttribute lists no agent),
  // so the CPU cannot be verified. A GPU agent is recorded and read back, so
  // use the next GPU, as peer does. One GPU means exit 2.
  int ndev = 0;
  HIP_OR_SETUP(hipGetDeviceCount(&ndev));
  if (ndev < 2) {
    std::fprintf(stderr,
                 "SETUP: advise needs >=2 GPUs: AccessedBy must name a "
                 "different agent than PreferredLocation, and ROCm only "
                 "reports GPU agents back (found %d)\n",
                 ndev);
    return kExitSetup;
  }
  const int accessed_dev = (opt.device + 1) % ndev;
  std::printf("advise: preferred_location=%d accessed_by=%d\n", opt.device,
              accessed_dev);

  auto one = [&](size_t bytes, const char* tag, Evidence ev) -> int {
    uint32_t* p = nullptr;
    HIP_OR_SETUP(hipMallocManaged(reinterpret_cast<void**>(&p), bytes,
                                  hipMemAttachGlobal));

    // AccessedBy names a different agent than PreferredLocation: a second
    // GPU. Setting it to the preferred device itself would be the trivial
    // case and would show nothing about AccessedBy.
    hipError_t a0 =
        hipMemAdvise(p, bytes, hipMemAdviseSetReadMostly, opt.device);
    hipError_t a1 =
        hipMemAdvise(p, bytes, hipMemAdviseSetPreferredLocation, opt.device);
    hipError_t a2 =
        hipMemAdvise(p, bytes, hipMemAdviseSetAccessedBy, accessed_dev);
    if (a0 == hipErrorNotSupported || a1 == hipErrorNotSupported ||
        a2 == hipErrorNotSupported) {
      std::fprintf(stderr, "SETUP: hipMemAdvise not supported on this device\n");
      (void)hipFree(p);
      return kExitSetup;
    }
    if (a0 != hipSuccess || a1 != hipSuccess || a2 != hipSuccess) {
      std::fprintf(stderr, "FAIL: hipMemAdvise errors %s %s %s\n",
                   hipGetErrorString(a0), hipGetErrorString(a1),
                   hipGetErrorString(a2));
      (void)hipFree(p);
      return kExitFail;
    }

    // The advice must actually be recorded on the range.
    int read_mostly = 0;
    int preferred = -2;
    hipError_t g0 = hipMemRangeGetAttribute(&read_mostly, sizeof(read_mostly),
                                            hipMemRangeAttributeReadMostly, p,
                                            bytes);
    hipError_t g1 = hipMemRangeGetAttribute(
        &preferred, sizeof(preferred), hipMemRangeAttributePreferredLocation,
        p, bytes);
    // AccessedBy returns a list of agents. Unused slots read back as the
    // invalid device id.
    int accessed[4] = {kInvalidDeviceId, kInvalidDeviceId, kInvalidDeviceId,
                       kInvalidDeviceId};
    hipError_t g2 = hipMemRangeGetAttribute(
        accessed, sizeof(accessed), hipMemRangeAttributeAccessedBy, p, bytes);
    if (g0 == hipErrorNotSupported || g1 == hipErrorNotSupported ||
        g2 == hipErrorNotSupported) {
      std::fprintf(stderr,
                   "SETUP: hipMemRangeGetAttribute not supported; advice "
                   "cannot be confirmed\n");
      (void)hipFree(p);
      return kExitSetup;
    }
    bool accessed_listed = false;
    for (int a : accessed)
      accessed_listed = accessed_listed || a == accessed_dev;
    if (g0 != hipSuccess || g1 != hipSuccess || g2 != hipSuccess ||
        read_mostly != 1 || preferred != opt.device || !accessed_listed) {
      std::fprintf(stderr,
                   "FAIL: [%s] advice not recorded: read_mostly=%d (%s) "
                   "preferred_location=%d (%s) accessed_by=[%d %d %d %d] "
                   "(%s), expected 1, %d, and device %d in the list\n",
                   tag, read_mostly, hipGetErrorString(g0), preferred,
                   hipGetErrorString(g1), accessed[0], accessed[1],
                   accessed[2], accessed[3], hipGetErrorString(g2), opt.device,
                   accessed_dev);
      (void)hipFree(p);
      return kExitFail;
    }
    std::printf("[%s] advice recorded read_mostly=%d preferred_location=%d "
                "accessed_by=[%d %d %d %d]\n",
                tag, read_mostly, preferred, accessed[0], accessed[1],
                accessed[2], accessed[3]);

    // No prefetch: placement must come from the advice, not from an explicit
    // migration that would override it.
    Walk w = make_walk(opt, opt.device);
    w.prefetch = false;
    w.evidence = ev;
    int rc = gpu_walk(p, bytes, opt.seed, w, tag);
    (void)hipFree(p);
    if (rc == kExitPass)
      std::printf("[%s] PASS\n", tag);
    return rc;
  };

  size_t in_vram = (total_b / 4 / sizeof(uint32_t)) * sizeof(uint32_t);
  if (in_vram < (64ull << 20))
    in_vram = 64ull << 20;
  // The advice has to change what happens, not just be recorded.
  //   In VRAM: PreferredLocation is this GPU, so first touch must take faults
  //   to populate VRAM (Faults) and nothing may be pushed out (no page_out).
  //   Oversubscribed: the same advice cannot make 1.25x fit, so the walk must
  //   take faults and evict.
  int rc = one(in_vram, "advise_in_vram", Evidence::FaultsNoEviction);
  if (rc != kExitPass)
    return rc;

  size_t over = 0;
  if (!factor_fits(1.25, total_b, ram_avail, over)) {
    std::fprintf(stderr, "SETUP: 1.25x does not fit host RAM for advise\n");
    return kExitSetup;
  }
  rc = one(over, "advise_oversub", Evidence::FaultsAndEviction);
  if (rc == kExitPass)
    std::printf("VERDICT: PASS advise\n");
  return rc;
}

int run_peer(const Options& opt) {
  int gate = require_fault_platform(opt.device, true);
  if (gate != kExitPass)
    return gate;

  int ndev = 0;
  HIP_OR_SETUP(hipGetDeviceCount(&ndev));
  if (ndev < 2) {
    std::fprintf(stderr, "SETUP: peer needs >=2 GPUs, found %d\n", ndev);
    return kExitSetup;
  }

  const int d0 = opt.device;
  const int d1 = (opt.device + 1) % ndev;
  hipDeviceProp_t p0{}, p1{};
  HIP_OR_SETUP(hipGetDeviceProperties(&p0, d0));
  HIP_OR_SETUP(hipGetDeviceProperties(&p1, d1));
  if (p0.integrated || p1.integrated) {
    std::fprintf(stderr, "SETUP: peer requires discrete GPUs\n");
    return kExitSetup;
  }
  if (std::strstr(p1.gcnArchName, "xnack+") == nullptr) {
    std::fprintf(stderr, "SETUP: peer device %d reports %s (XNACK off)\n", d1,
                 p1.gcnArchName);
    return kExitSetup;
  }
  char pci1[32];
  format_pci(p1, pci1, sizeof(pci1));
  std::printf("peer: d0=%d d1=%d peer_pci=%s\n", d0, d1, pci1);

  const size_t smaller = std::min(static_cast<size_t>(p0.totalGlobalMem),
                                  static_cast<size_t>(p1.totalGlobalMem));
  size_t bytes = 0;
  if (!factor_fits(1.25, smaller, host_ram_for_sizing(), bytes)) {
    std::fprintf(stderr, "SETUP: peer footprint does not fit host RAM\n");
    return kExitSetup;
  }

  HIP_OR_SETUP(hipSetDevice(d0));
  uint32_t* p = nullptr;
  HIP_OR_SETUP(hipMallocManaged(reinterpret_cast<void**>(&p), bytes,
                                hipMemAttachGlobal));

  // Each device writes, then the other device must read that data back.
  // Eviction is only required on a device the buffer actually overflows.
  auto evidence_for = [&](const hipDeviceProp_t& props, bool prefetch) {
    return bytes > static_cast<size_t>(props.totalGlobalMem)
               ? oversub_evidence(prefetch)
               : Evidence::None;
  };
  Walk w0 = make_walk(opt, d0);
  w0.evidence = evidence_for(p0, w0.prefetch);
  int rc = gpu_walk(p, bytes, opt.seed, w0, "peer_d0_write");
  if (rc == kExitPass) {
    HIP_OR_SETUP(hipSetDevice(d1));
    Walk r1 = make_walk(opt, d1);
    r1.fill = false;
    rc = gpu_walk(p, bytes, opt.seed, r1, "peer_d1_reads_d0");
  }
  if (rc == kExitPass) {
    Walk w1 = make_walk(opt, d1);
    w1.evidence = evidence_for(p1, w1.prefetch);
    rc = gpu_walk(p, bytes, opt.seed + 7u, w1, "peer_d1_write");
  }
  if (rc == kExitPass) {
    HIP_OR_SETUP(hipSetDevice(d0));
    Walk r0 = make_walk(opt, d0);
    r0.fill = false;
    rc = gpu_walk(p, bytes, opt.seed + 7u, r0, "peer_d0_reads_d1");
  }
  (void)hipFree(p);
  if (rc == kExitPass)
    std::printf("VERDICT: PASS peer d0=%d d1=%d bytes=%zu MiB\n", d0, d1,
                bytes >> 20);
  return rc;
}

int run_thrash(const Options& opt) {
  int gate = require_fault_platform(opt.device, true);
  if (gate != kExitPass)
    return gate;
  if (opt.duration_sec <= 0) {
    std::fprintf(stderr, "SETUP: --duration-sec must be > 0\n");
    return kExitSetup;
  }
  HIP_OR_SETUP(hipSetDevice(opt.device));

  size_t free_b = 0, total_b = 0;
  HIP_OR_SETUP(hipMemGetInfo(&free_b, &total_b));
  const size_t ram_avail = host_ram_for_sizing();
  print_sizes(total_b, free_b, ram_avail);
  size_t bytes = 0;
  if (!factor_fits(1.25, total_b, ram_avail, bytes)) {
    std::fprintf(stderr, "SETUP: 1.25x does not fit host RAM\n");
    return kExitSetup;
  }

  uint32_t* p = nullptr;
  HIP_OR_SETUP(hipMallocManaged(reinterpret_cast<void**>(&p), bytes,
                                hipMemAttachGlobal));

  Walk w = make_walk(opt, opt.device);
  w.evidence = oversub_evidence(w.prefetch);
  const auto t0 = std::chrono::steady_clock::now();
  int round = 0;
  while (true) {
    const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                             std::chrono::steady_clock::now() - t0)
                             .count();
    if (elapsed >= opt.duration_sec)
      break;
    char tag[48];
    std::snprintf(tag, sizeof(tag), "thrash_r%d", round);
    int rc = gpu_walk(p, bytes, opt.seed + static_cast<uint32_t>(round), w,
                      tag);
    if (rc != kExitPass) {
      (void)hipFree(p);
      return rc;
    }
    ++round;
    std::printf("thrash round=%d elapsed_s=%lld\n", round,
                static_cast<long long>(elapsed));
    std::fflush(stdout);
  }
  (void)hipFree(p);
  if (round < 1) {
    std::fprintf(stderr, "FAIL: thrash completed no rounds\n");
    return kExitFail;
  }
  std::printf("VERDICT: PASS thrash rounds=%d duration_sec=%d\n", round,
              opt.duration_sec);
  return kExitPass;
}

int run_procs(const Options& opt) {
#if defined(_WIN32)
  std::fprintf(stderr, "SETUP: procs subtest is Linux-only\n");
  return kExitSetup;
#else
  int gate = require_fault_platform(opt.device, true);
  if (gate != kExitPass)
    return gate;

  if (opt.nprocs < 2) {
    std::fprintf(stderr, "SETUP: --nprocs must be >= 2\n");
    return kExitSetup;
  }

  // Every child holds a full 1.25x buffer, so the host must back all of them
  // at once. Each child only checks its own size, before its siblings have
  // touched memory, so the parent checks the total.
  HIP_OR_SETUP(hipSetDevice(opt.device));
  size_t free_b = 0, total_b = 0;
  HIP_OR_SETUP(hipMemGetInfo(&free_b, &total_b));
  const size_t ram_avail = host_ram_for_sizing();
  print_sizes(total_b, free_b, ram_avail);
  size_t bytes = 0;
  if (!factor_fits(1.25, total_b, SIZE_MAX, bytes)) {
    std::fprintf(stderr, "SETUP: cannot size a 1.25x child buffer\n");
    return kExitSetup;
  }
  const double need = static_cast<double>(bytes) * opt.nprocs +
                      static_cast<double>(kMinFreeRamBytes);
  if (ram_avail > 0 && need > static_cast<double>(ram_avail)) {
    std::fprintf(stderr,
                 "SETUP: %d children x %zu MiB does not fit host RAM "
                 "(%zu MiB available); lower --nprocs\n",
                 opt.nprocs, bytes >> 20, ram_avail >> 20);
    return kExitSetup;
  }

  std::vector<std::string> base_args = {"/proc/self/exe", "--subtest", "touch",
                                        "--device", std::to_string(opt.device),
                                        "--factor", "1.25",
                                        "--chunk-mib",
                                        std::to_string(opt.chunk_bytes >> 20),
                                        "--stall-sec",
                                        std::to_string(opt.stall_sec)};
  if (!opt.prefetch_chunks)
    base_args.push_back("--no-prefetch");

  std::fflush(stdout);
  std::fflush(stderr);
  std::vector<pid_t> kids;
  kids.reserve(static_cast<size_t>(opt.nprocs));
  for (int i = 0; i < opt.nprocs; ++i) {
    std::vector<std::string> args = base_args;
    args.push_back("--seed");
    args.push_back(std::to_string(opt.seed + static_cast<uint32_t>(i)));
    // Each child writes any stall diagnostics under its own directory.
    args.push_back("--results-dir");
    args.push_back(opt.results_dir + "/child" + std::to_string(i));
    pid_t pid = fork();
    if (pid < 0) {
      std::fprintf(stderr, "FAIL: fork failed errno=%d\n", errno);
      for (pid_t k : kids)
        (void)waitpid(k, nullptr, 0);
      return kExitFail;
    }
    if (pid == 0) {
      std::vector<char*> cargv;
      for (auto& s : args)
        cargv.push_back(const_cast<char*>(s.c_str()));
      cargv.push_back(nullptr);
      setenv("HSA_XNACK", "1", 1);
      execv("/proc/self/exe", cargv.data());
      _exit(127);
    }
    kids.push_back(pid);
  }

  int passed = 0, failed = 0, setup = 0;
  for (pid_t pid : kids) {
    int status = 0;
    if (waitpid(pid, &status, 0) < 0) {
      std::printf("procs child pid=%d wait failed errno=%d\n",
                  static_cast<int>(pid), errno);
      ++failed;
      continue;
    }
    if (!WIFEXITED(status)) {
      std::printf("procs child pid=%d killed by signal %d\n",
                  static_cast<int>(pid),
                  WIFSIGNALED(status) ? WTERMSIG(status) : -1);
      ++failed;
      continue;
    }
    const int code = WEXITSTATUS(status);
    std::printf("procs child pid=%d exit=%d\n", static_cast<int>(pid), code);
    if (code == kExitPass)
      ++passed;
    else if (code == kExitSetup)
      ++setup;
    else
      ++failed;  // includes 127 = exec failed
  }
  std::printf("procs passed=%d failed=%d setup=%d of %d\n", passed, failed,
              setup, opt.nprocs);
  if (failed > 0)
    return kExitFail;
  if (passed != opt.nprocs) {
    std::fprintf(stderr,
                 "SETUP: only %d of %d children ran to a pass; concurrency "
                 "was not exercised\n",
                 passed, opt.nprocs);
    return kExitSetup;
  }
  std::printf("VERDICT: PASS procs n=%d\n", opt.nprocs);
  return kExitPass;
#endif
}

int run_oom(const Options& opt) {
#if defined(_WIN32)
  std::fprintf(stderr, "SETUP: oom address-space cap is Linux-only\n");
  return kExitSetup;
#else
  int gate = require_fault_platform(opt.device, true);
  if (gate != kExitPass)
    return gate;
  HIP_OR_SETUP(hipSetDevice(opt.device));

  size_t free_b = 0, total_b = 0;
  HIP_OR_SETUP(hipMemGetInfo(&free_b, &total_b));
  std::printf("VRAM total=%zu MiB free=%zu MiB\n", total_b >> 20, free_b >> 20);

  // hipMallocManaged reserves virtual address space and does not commit RAM
  // until the pages are written. On MI325X, 64 VRAM-sized reservations
  // (~16 TiB) all succeeded, so a loop of bare allocs never returns
  // hipErrorOutOfMemory and would invite the OOM killer if those pages were
  // touched. Cap this process's address space instead: one VRAM-sized managed
  // alloc is allowed, the next one must fail, and a small alloc must work
  // after the big block is released. This exercises HIP's error reporting
  // and recovery, not physical memory exhaustion.
  size_t chunk = total_b;
  if (chunk < (256ull << 20))
    chunk = 256ull << 20;

  void* block = nullptr;
  hipError_t st = hipMallocManaged(&block, chunk, hipMemAttachGlobal);
  if (st != hipSuccess) {
    std::fprintf(stderr, "SETUP: first managed alloc of %zu MiB failed: %s\n",
                 chunk >> 20, hipGetErrorString(st));
    return kExitSetup;
  }
  std::printf("oom allocated block 0 size=%zu MiB\n", chunk >> 20);
  std::fflush(stdout);

  const size_t touch = std::min(normalize_chunk(opt.chunk_bytes), chunk);
  Walk w = make_walk(opt, opt.device);
  int trc = gpu_walk(reinterpret_cast<uint32_t*>(block), touch, opt.seed, w,
                     "oom_block0");
  if (trc != kExitPass) {
    (void)hipFree(block);
    return trc;
  }
  std::printf("oom touched %zu MiB of block 0\n", touch >> 20);
  std::fflush(stdout);

  const size_t vm = proc_vm_size_bytes();
  if (vm == 0) {
    (void)hipFree(block);
    std::fprintf(stderr, "SETUP: VmSize unavailable\n");
    return kExitSetup;
  }
  struct rlimit saved {};
  if (getrlimit(RLIMIT_AS, &saved) != 0) {
    (void)hipFree(block);
    std::fprintf(stderr, "SETUP: getrlimit(RLIMIT_AS) failed errno=%d\n",
                 errno);
    return kExitSetup;
  }
  const size_t slack = 64ull << 20;
  const rlim_t cap = static_cast<rlim_t>(vm + slack);
  if (saved.rlim_max != RLIM_INFINITY && cap > saved.rlim_max) {
    (void)hipFree(block);
    std::fprintf(stderr,
                 "SETUP: RLIMIT_AS hard max is below VmSize+slack\n");
    return kExitSetup;
  }
  struct rlimit capped = saved;
  capped.rlim_cur = cap;
  if (setrlimit(RLIMIT_AS, &capped) != 0) {
    (void)hipFree(block);
    std::fprintf(stderr, "SETUP: setrlimit(RLIMIT_AS) failed errno=%d\n",
                 errno);
    return kExitSetup;
  }
  std::printf("oom rlimit_as cap=%zu MiB vm=%zu MiB\n",
              static_cast<size_t>(cap) >> 20, vm >> 20);
  std::fflush(stdout);

  void* extra = nullptr;
  hipError_t last = hipMallocManaged(&extra, chunk, hipMemAttachGlobal);
  if (last == hipSuccess)
    (void)hipFree(extra);
  (void)hipFree(block);
  (void)setrlimit(RLIMIT_AS, &saved);

  if (last == hipSuccess) {
    std::fprintf(stderr,
                 "FAIL: hipMallocManaged(%zu MiB) succeeded with RLIMIT_AS "
                 "capped at VmSize+64MiB; the driver did not charge the "
                 "reservation against the process address space\n",
                 chunk >> 20);
    return kExitFail;
  }
  if (last != hipErrorOutOfMemory) {
    std::fprintf(stderr, "FAIL: expected hipErrorOutOfMemory, got %s\n",
                 hipGetErrorString(last));
    return kExitFail;
  }
  std::printf("oom next alloc: %s\n", hipGetErrorString(last));
  std::fflush(stdout);

  // The failed allocation above leaves hipErrorOutOfMemory stored as this
  // thread's last HIP error. hipGetLastError() returns that stored error, not
  // just launch errors, and only a read clears it. gpu_walk calls it right
  // after each kernel launch, so without this read the recovery walk would
  // report the expected out-of-memory as a launch failure.
  const hipError_t stale = hipGetLastError();
  std::printf("oom cleared stored error: %s\n", hipGetErrorString(stale));
  if (stale != hipSuccess && stale != hipErrorOutOfMemory) {
    std::fprintf(stderr,
                 "FAIL: unexpected stored HIP error after the OOM: %s\n",
                 hipGetErrorString(stale));
    return kExitFail;
  }
  size_t rec_free = 0, rec_total = 0;
  if (hipMemGetInfo(&rec_free, &rec_total) == hipSuccess)
    std::printf("oom before recovery: VRAM free=%zu MiB total=%zu MiB\n",
                rec_free >> 20, rec_total >> 20);
  std::fflush(stdout);

  // Recovery: a fresh managed allocation must be usable, not just granted.
  uint32_t* small = nullptr;
  const size_t small_bytes = 4ull << 20;
  hipError_t small_st = hipMallocManaged(reinterpret_cast<void**>(&small),
                                         small_bytes, hipMemAttachGlobal);
  if (small_st != hipSuccess) {
    std::fprintf(stderr, "FAIL: small post-OOM allocation failed: %s\n",
                 hipGetErrorString(small_st));
    return kExitFail;
  }
  int src = gpu_walk(small, small_bytes, opt.seed + 1u, w, "oom_recovery");
  (void)hipFree(small);
  if (src != kExitPass)
    return src;
  std::printf("VERDICT: PASS oom blocks_before=1 last=%s\n",
              hipGetErrorString(last));
  return kExitPass;
#endif
}

}  // namespace

int main(int argc, char** argv) {
  Options opt;
  if (!parse_args(argc, argv, opt)) {
    usage(argv[0]);
    return kExitSetup;
  }

  // Stall diagnostics are written under this directory (see
  // capture_stall_diagnostics). Set it before any watchdog thread exists.
  g_results_dir = opt.results_dir;

  // Set HSA_XNACK before any HIP init except for xnack0 (the caller must set 0).
  if (opt.subtest != "xnack0") {
#if defined(_WIN32)
    _putenv_s("HSA_XNACK", "1");
#else
    setenv("HSA_XNACK", "1", 1);
#endif
  }

  std::printf("hmm_um_oversub subtest=%s device=%d pid=%d\n",
              opt.subtest.c_str(), opt.device, static_cast<int>(getpid()));
  std::fflush(stdout);

  if (opt.subtest == "touch")
    return run_touch(opt);
  if (opt.subtest == "xnack0")
    return run_xnack0(opt);
  if (opt.subtest == "writers")
    return run_writers(opt);
  if (opt.subtest == "sysalloc")
    return run_sysalloc(opt);
  if (opt.subtest == "sparse")
    return run_sparse(opt);
  if (opt.subtest == "prefetch")
    return run_prefetch(opt);
  if (opt.subtest == "advise")
    return run_advise(opt);
  if (opt.subtest == "peer")
    return run_peer(opt);
  if (opt.subtest == "thrash")
    return run_thrash(opt);
  if (opt.subtest == "procs")
    return run_procs(opt);
  if (opt.subtest == "oom")
    return run_oom(opt);

  std::fprintf(stderr, "SETUP: unknown subtest '%s'\n", opt.subtest.c_str());
  return kExitSetup;
}

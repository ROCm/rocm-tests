// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// gpu_tenant_workload.cpp - per-container GPU workload for multi-tenant robustness.
//
// Allocates guard-word buffers on one GPU, fills them with seeded patterns, runs a light
// compute kernel, and verifies all patterns are intact. Each container gets a unique --seed
// so cross-container writes are detectable (buffer from seed 1 != buffer from seed 2).
//
// When --results-dir is set, writes a results file containing the GPU PCI bus ID.
// The orchestrator uses these to verify that all containers targeted the same
// physical GPU.
//
// Exit codes: 0 = pass, 1 = corruption found, 2 = HIP error.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Helpers (self-contained — no external headers needed inside the container)
// ---------------------------------------------------------------------------

#define HIP_CHECK(expr)                                                              \
    do {                                                                             \
        hipError_t _e = (expr);                                                      \
        if (_e != hipSuccess) {                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d %s -> %s (%d)\n", __FILE__, __LINE__, \
                         #expr, hipGetErrorString(_e), static_cast<int>(_e));        \
            std::exit(2);                                                            \
        }                                                                            \
    } while (0)

__host__ __device__ inline uint32_t expected_value(uint32_t seed, uint64_t index) {
    uint32_t x = seed * 2654435761u + static_cast<uint32_t>(index) * 40503u;
    x ^= x >> 15;
    x *= 2246822519u;
    x ^= x >> 13;
    return x;
}

__global__ void fill_pattern(uint32_t* buf, uint64_t count, uint32_t seed) {
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x; i < count;
         i += stride)
        buf[i] = expected_value(seed, i);
}

__global__ void verify_pattern(const uint32_t* buf, uint64_t count, uint32_t seed,
                               unsigned long long* mismatches,
                               unsigned long long* first_bad_index) {
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x; i < count;
         i += stride) {
        if (buf[i] != expected_value(seed, i)) {
            atomicAdd(mismatches, 1ULL);
            atomicMin(first_bad_index, static_cast<unsigned long long>(i));
        }
    }
}

__global__ void touch_compute(uint32_t* buf, uint64_t count, uint32_t seed, int iters,
                              unsigned long long* sink) {
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    unsigned long long acc = 0;
    for (uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x; i < count;
         i += stride) {
        uint32_t v = buf[i];
        for (int k = 0; k < iters; ++k)
            v = v * 1664525u + 1013904223u;
        acc += v;
        buf[i] = expected_value(seed, i);
    }
    if (acc == ~0ULL) atomicAdd(sink, acc);
}

struct LaunchDims { int blocks, threads; };
static LaunchDims launch_for(uint64_t count) {
    const int threads = 256;
    uint64_t want = (count + threads - 1) / threads;
    int blocks = static_cast<int>(want > 4096 ? 4096 : (want == 0 ? 1 : want));
    return {blocks, threads};
}

static unsigned long long verify_buffer(uint32_t* dev_buf, uint64_t count, uint32_t seed,
                                        unsigned long long* dev_scratch,
                                        unsigned long long* first_bad_out) {
    unsigned long long host_init[2] = {0ULL, ~0ULL};
    HIP_CHECK(hipMemcpy(dev_scratch, host_init, sizeof(host_init), hipMemcpyHostToDevice));
    LaunchDims d = launch_for(count);
    hipLaunchKernelGGL(verify_pattern, dim3(d.blocks), dim3(d.threads), 0, 0,
                       dev_buf, count, seed, dev_scratch, dev_scratch + 1);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());
    unsigned long long host_out[2] = {0ULL, 0ULL};
    HIP_CHECK(hipMemcpy(host_out, dev_scratch, sizeof(host_out), hipMemcpyDeviceToHost));
    if (first_bad_out) *first_bad_out = host_out[1];
    return host_out[0];
}

// ---------------------------------------------------------------------------
// Guard-word buffer
// ---------------------------------------------------------------------------

struct Buf {
    uint32_t* base = nullptr;
    uint64_t guard = 0;
    uint64_t payload = 0;
    uint32_t seed = 0;

    uint32_t* data() const { return base + guard; }
    uint32_t* tail() const { return base + guard + payload; }
    uint32_t head_seed() const { return seed ^ 0xBBBB0001u; }
    uint32_t tail_seed() const { return seed ^ 0xBBBB0002u; }
    size_t total_bytes() const { return (payload + 2 * guard) * sizeof(uint32_t); }
};

static bool make_buf(size_t payload_bytes, uint32_t seed, uint64_t guard, Buf* out) {
    Buf b;
    b.seed = seed;
    b.guard = guard;
    b.payload = payload_bytes / sizeof(uint32_t);
    if (b.payload == 0) b.payload = 1;
    if (hipMalloc(&b.base, b.total_bytes()) != hipSuccess) {
        (void)hipGetLastError();
        return false;
    }
    auto fill = [&](uint32_t* p, uint64_t n, uint32_t s) {
        LaunchDims d = launch_for(n);
        hipLaunchKernelGGL(fill_pattern, dim3(d.blocks), dim3(d.threads), 0, 0, p, n, s);
        HIP_CHECK(hipGetLastError());
    };
    if (guard) fill(b.base, guard, b.head_seed());
    fill(b.data(), b.payload, b.seed);
    if (guard) fill(b.tail(), guard, b.tail_seed());
    HIP_CHECK(hipDeviceSynchronize());
    *out = b;
    return true;
}

static bool check_buf(const Buf& b, unsigned long long* scratch,
                       const char* id, int iter) {
    struct Region { const char* name; uint32_t* base; uint32_t seed; uint64_t count; };
    Region regions[3] = {
        {"head-guard", b.base, b.head_seed(), b.guard},
        {"payload",    b.data(), b.seed,       b.payload},
        {"tail-guard", b.tail(), b.tail_seed(), b.guard},
    };
    for (const Region& r : regions) {
        if (r.count == 0) continue;
        unsigned long long first_bad = 0;
        unsigned long long bad = verify_buffer(r.base, r.count, r.seed, scratch, &first_bad);
        if (bad != 0) {
            std::fprintf(stderr,
                "[FAIL] %s iter=%d seed=%u region=%s bad=%llu first=%llu\n",
                id, iter, b.seed, r.name, bad, first_bad);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Results file — written after all iterations pass so the orchestrator can
// verify all containers targeted the same physical GPU.
// ---------------------------------------------------------------------------

static void write_results(const char* dir, const char* id, const char* pci_bus_id,
                          int device_count) {
    char path[512];
    std::snprintf(path, sizeof(path), "%s/%s.results", dir, id);
    FILE* f = std::fopen(path, "w");
    if (!f) {
        std::fprintf(stderr, "[WARN] cannot write results to %s\n", path);
        return;
    }
    std::fprintf(f, "id=%s\n", id);
    std::fprintf(f, "pci_bus_id=%s\n", pci_bus_id);
    std::fprintf(f, "device_count=%d\n", device_count);
    std::fclose(f);
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

static void usage(const char* argv0) {
    std::printf(
        "usage: %s [options]\n"
        "  --id NAME          container identifier (printed in logs)\n"
        "  --seed N           base seed for pattern generation (default 1)\n"
        "  --alloc-pct F      percentage of free VRAM to allocate (default 20)\n"
        "  --iterations N     number of alloc-compute-verify cycles (default 50)\n"
        "  --buf-mb N         individual buffer size in MiB (default 32)\n"
        "  --guard-bytes N    guard region on each side of every buffer (default 256)\n"
        "  --compute-iters N  compute kernel iterations per buffer (default 8)\n"
        "  --device N         GPU index (default 0)\n"
        "  --results-dir DIR  write results file for cross-container verification\n",
        argv0);
}

// Minimal long-option parser (same as rt::Args).
static const char* find_arg(int argc, char** argv, const char* name) {
    std::string flag = std::string("--") + name;
    for (int i = 1; i < argc; ++i) {
        if (flag == argv[i]) {
            if (i + 1 < argc && argv[i + 1][0] != '-') return argv[i + 1];
            return "1";
        }
        size_t len = flag.size();
        if (std::strncmp(argv[i], flag.c_str(), len) == 0 && argv[i][len] == '=')
            return argv[i] + len + 1;
    }
    return nullptr;
}
static bool has_arg(int argc, char** argv, const char* name) {
    return find_arg(argc, argv, name) != nullptr;
}
static long long get_ll(int argc, char** argv, const char* name, long long fb) {
    const char* v = find_arg(argc, argv, name);
    return v ? std::strtoll(v, nullptr, 10) : fb;
}
static double get_dbl(int argc, char** argv, const char* name, double fb) {
    const char* v = find_arg(argc, argv, name);
    return v ? std::strtod(v, nullptr) : fb;
}
static const char* get_str(int argc, char** argv, const char* name, const char* fb) {
    const char* v = find_arg(argc, argv, name);
    return v ? v : fb;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    if (has_arg(argc, argv, "help")) { usage(argv[0]); return 0; }

    const char* id         = get_str(argc, argv, "id", "tenant");
    int device             = static_cast<int>(get_ll(argc, argv, "device", 0));
    uint32_t base_seed     = static_cast<uint32_t>(get_ll(argc, argv, "seed", 1));
    double alloc_pct       = get_dbl(argc, argv, "alloc-pct", 20.0);
    long long iterations   = get_ll(argc, argv, "iterations", 50);
    long long buf_mb       = get_ll(argc, argv, "buf-mb", 32);
    uint64_t guard         = static_cast<uint64_t>(get_ll(argc, argv, "guard-bytes", 256))
                             / sizeof(uint32_t);
    int compute_iters      = static_cast<int>(get_ll(argc, argv, "compute-iters", 8));
    const char* results_dir = get_str(argc, argv, "results-dir", "");

    // Verify GPU visibility — when ROCR_VISIBLE_DEVICES is set by the orchestrator,
    // the container should see exactly 1 GPU.
    int device_count = 0;
    HIP_CHECK(hipGetDeviceCount(&device_count));
    if (device_count == 0) {
        std::fprintf(stderr, "[FAIL] %s: no GPUs visible in container\n", id);
        return 2;
    }
    std::printf("[%s] visible GPUs: %d\n", id, device_count);

    HIP_CHECK(hipSetDevice(device));

    hipDeviceProp_t props{};
    HIP_CHECK(hipGetDeviceProperties(&props, device));

    // Get PCI bus ID for cross-container GPU identity verification.
    char pci_bus_id[64] = {};
    if (hipDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), device) != hipSuccess)
        std::snprintf(pci_bus_id, sizeof(pci_bus_id), "unknown");

    size_t free_bytes = 0, total_bytes = 0;
    HIP_CHECK(hipMemGetInfo(&free_bytes, &total_bytes));

    std::printf("=== %s ===\n", id);
    std::printf("device  : %d (%s, %s)\n", device, props.name, props.gcnArchName);
    std::printf("pci_bus : %s\n", pci_bus_id);
    std::printf("vram    : %.0f MiB total, %.0f MiB free\n",
                total_bytes / (1024.0 * 1024.0), free_bytes / (1024.0 * 1024.0));
    std::printf("config  : seed=%u alloc=%.0f%% iters=%lld buf=%lld MiB guard=%llu words "
                "compute=%d\n", base_seed, alloc_pct, iterations, buf_mb,
                static_cast<unsigned long long>(guard), compute_iters);
    std::fflush(stdout);

    unsigned long long* scratch = nullptr;
    HIP_CHECK(hipMalloc(&scratch, 2 * sizeof(unsigned long long)));
    unsigned long long* sink = nullptr;
    HIP_CHECK(hipMalloc(&sink, sizeof(unsigned long long)));
    HIP_CHECK(hipMemset(sink, 0, sizeof(unsigned long long)));

    size_t target_bytes = static_cast<size_t>(free_bytes * alloc_pct / 100.0);
    size_t buf_bytes = static_cast<size_t>(buf_mb) << 20;
    uint32_t next_seed = base_seed;

    auto t_start = std::chrono::steady_clock::now();

    for (long long it = 0; it < iterations; ++it) {
        // 1. Allocate guard-word buffers up to target.
        std::vector<Buf> bufs;
        size_t held = 0;
        while (held < target_bytes) {
            Buf b;
            if (!make_buf(buf_bytes, next_seed++, guard, &b))
                break;
            held += b.total_bytes();
            bufs.push_back(b);
        }
        HIP_CHECK(hipDeviceSynchronize());

        // 2. Run compute kernel over each buffer.
        if (compute_iters > 0) {
            for (Buf& b : bufs) {
                LaunchDims d = launch_for(b.payload);
                hipLaunchKernelGGL(touch_compute, dim3(d.blocks), dim3(d.threads), 0, 0,
                                   b.data(), b.payload, b.seed, compute_iters, sink);
                HIP_CHECK(hipGetLastError());
            }
            HIP_CHECK(hipDeviceSynchronize());
        }

        // 3. Verify every buffer.
        bool corrupted = false;
        for (const Buf& b : bufs) {
            if (!check_buf(b, scratch, id, static_cast<int>(it))) {
                std::printf("[FAIL] %s: corruption at iteration %lld\n", id, it);
                corrupted = true;
                break;
            }
        }

        // 4. Free everything.
        for (Buf& b : bufs) HIP_CHECK(hipFree(b.base));
        HIP_CHECK(hipDeviceSynchronize());

        if (corrupted) {
            hipFree(sink);
            hipFree(scratch);
            return 1;
        }

        if (it % 10 == 0 || it == iterations - 1) {
            double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_start).count();
            std::printf("[%s] %3lld/%lld clean  bufs=%zu held=%.0f MiB  (%.0fs)\n",
                        id, it, iterations, bufs.size(),
                        held / (1024.0 * 1024.0), elapsed);
            std::fflush(stdout);
        }
    }

    HIP_CHECK(hipFree(sink));
    HIP_CHECK(hipFree(scratch));

    // Write results file for orchestrator verification.
    if (results_dir[0] != '\0')
        write_results(results_dir, id, pci_bus_id, device_count);

    std::printf("[PASS] %s: %lld iterations, no corruption (seed=%u)\n", id, iterations, base_seed);
    return 0;
}

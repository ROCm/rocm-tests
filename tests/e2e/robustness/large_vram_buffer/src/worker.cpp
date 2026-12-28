// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// worker.cpp — one process of the multi-process VRAM robustness test.
//
// Lifecycle: select GPU -> reserve VRAM in chunks -> fill a unique,
// per-process pattern -> (optional) barrier -> run deterministic compute
// -> verify every element -> free. Exit code 0 = clean, nonzero = corruption.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <chrono>
#include <thread>
#include <filesystem>
#include <fstream>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

static int workerPid() {
#ifdef _WIN32
    return _getpid();
#else
    return static_cast<int>(getpid());
#endif
}

#define HIP_CHECK(cmd)                                                        \
    do {                                                                      \
        hipError_t _e = (cmd);                                                \
        if (_e != hipSuccess) {                                               \
            fprintf(stderr, "[pid %d] HIP error %s (%d) at %s:%d\n",          \
                    workerPid(), hipGetErrorString(_e), _e, __FILE__, __LINE__); \
            std::exit(2);                                                     \
        }                                                                     \
    } while (0)

#define HIP_LAUNCH(kernel, grid, block, ...)                                   \
    do {                                                                      \
        kernel<<<grid, block>>>(__VA_ARGS__);                                 \
        HIP_CHECK(hipGetLastError());                                         \
    } while (0)

static void usage(const char* prog) {
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  --device N         HIP device (default 0)\n"
            "  --bytes N          Total VRAM to reserve (default 1 GiB)\n"
            "  --chunk-bytes N    Allocation chunk size (default 256 MiB)\n"
            "  --iters N          LCG steps per element (default 200)\n"
            "  --seed N           Pattern seed (default pid)\n"
            "  --id N             Worker id for barrier/reporting (default 0)\n"
            "  --nprocs N         Total workers sharing the barrier (default 1)\n"
            "  --barrier-dir DIR  File-based barrier directory\n"
            "  --query-free       Print free VRAM bytes on --device and exit\n"
            "  --count            Print visible HIP device count and exit\n",
            prog);
}

// ---- The shared, deterministic pattern & transform -------------------------
// Both fill and verify agree on these, so we never need a host-side copy of
// the data — the "expected" value is always recomputable from (seed, index).

__host__ __device__ inline uint32_t initialPattern(uint32_t seed, uint64_t idx) {
    // Mix the per-process seed with the global element index.
    return (uint32_t)(seed * 2654435761u) ^ (uint32_t)(idx * 2246822519u);
}

// One LCG step — cheap ALU work that we iterate to stress the compute units.
__host__ __device__ inline uint32_t lcgStep(uint32_t x) {
    return x * 1664525u + 1013904223u;
}

// ---- Kernels ---------------------------------------------------------------

__global__ void fillKernel(uint32_t* buf, uint64_t n, uint32_t seed) {
    uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride)
        buf[i] = initialPattern(seed, i);
}

// Apply `iters` LCG steps to every element. This is the "stress" work.
__global__ void stressKernel(uint32_t* buf, uint64_t n, uint32_t iters) {
    uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        uint32_t x = buf[i];
        for (uint32_t k = 0; k < iters; ++k) x = lcgStep(x);
        buf[i] = x;
    }
}

// Recompute the expected value (initial pattern + iters LCG steps) and compare.
// Any mismatch means the memory did not hold its value under load.
__global__ void verifyKernel(const uint32_t* buf, uint64_t n, uint32_t seed,
                             uint32_t iters, unsigned long long* errorCount) {
    uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) {
        uint32_t expected = initialPattern(seed, i);
        for (uint32_t k = 0; k < iters; ++k) expected = lcgStep(expected);
        if (buf[i] != expected)
            atomicAdd(errorCount, 1ull);
    }
}

// ---- Simple file-based barrier (optional) ----------------------------------
// Each worker drops a file, then spins until `nprocs` files exist, so all
// processes reach peak load simultaneously.
static bool barrierWait(const std::string& dir, int id, int nprocs) {
    if (dir.empty()) return true;

    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(dir, ec);
    {
        std::ofstream ready(fs::path(dir) / ("ready_" + std::to_string(id)));
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(5);
    while (std::chrono::steady_clock::now() < deadline) {
        int count = 0;
        for (int p = 0; p < nprocs; ++p) {
            if (fs::exists(fs::path(dir) / ("ready_" + std::to_string(p)))) ++count;
        }
        if (count >= nprocs) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    fprintf(stderr, "[pid %d id %d] FAILED: barrier timeout (%d procs)\n",
            workerPid(), id, nprocs);
    return false;
}

int main(int argc, char** argv) {
    // ---- Defaults; all overridable via CLI ----
    int      device     = 0;
    size_t   totalBytes = 1ull << 30;   // total VRAM this worker reserves
    size_t   chunkBytes = 256ull << 20; // 256 MiB per chunk
    uint32_t iters      = 200;          // LCG steps = compute intensity
    uint32_t seed       = (uint32_t)workerPid();
    int      id         = 0;
    int      nprocs     = 1;
    bool     queryFree  = false;
    bool     countOnly  = false;
    std::string barrierDir;

    for (int a = 1; a < argc; ++a) {
        std::string s = argv[a];
        auto next = [&]() -> const char* {
            if (a + 1 >= argc) {
                usage(argv[0]);
                std::exit(2);
            }
            return argv[++a];
        };

        if      (s == "--device")      device     = atoi(next());
        else if (s == "--bytes")       totalBytes = strtoull(next(), nullptr, 10);
        else if (s == "--chunk-bytes") chunkBytes = strtoull(next(), nullptr, 10);
        else if (s == "--iters")       iters      = (uint32_t)atoi(next());
        else if (s == "--seed")        seed       = (uint32_t)strtoul(next(), nullptr, 10);
        else if (s == "--id")          id         = atoi(next());
        else if (s == "--nprocs")      nprocs     = atoi(next());
        else if (s == "--barrier-dir") barrierDir = next();
        else if (s == "--query-free")  queryFree  = true;
        else if (s == "--count")       countOnly  = true;
        else {
            fprintf(stderr, "Unknown option: %s\n", s.c_str());
            usage(argv[0]);
            std::exit(2);
        }
    }

    if (countOnly) {
        int n = 0;
        HIP_CHECK(hipGetDeviceCount(&n));
        printf("%d\n", n);
        return 0;
    }

    HIP_CHECK(hipSetDevice(device));

    if (queryFree) {
        size_t freeB = 0, totalB = 0;
        HIP_CHECK(hipMemGetInfo(&freeB, &totalB));
        printf("%zu\n", freeB);
        return 0;
    }

    if (chunkBytes == 0) {
        fprintf(stderr, "[pid %d id %d] FAILED: --chunk-bytes must be > 0\n",
                workerPid(), id);
        return 1;
    }

    hipDeviceProp_t props;
    HIP_CHECK(hipGetDeviceProperties(&props, device));

    size_t numChunks = (totalBytes + chunkBytes - 1) / chunkBytes;
    if (numChunks == 0) numChunks = 1;
    uint64_t elemsPerChunk = chunkBytes / sizeof(uint32_t);

    printf("[pid %d id %d] GPU %d (%s): reserving %zu chunks x %.0f MiB = %.2f GiB, seed=%u\n",
           workerPid(), id, device, props.name, numChunks,
           chunkBytes / (1024.0 * 1024.0),
           numChunks * chunkBytes / (1024.0 * 1024.0 * 1024.0), seed);

    // ---- Reserve VRAM in chunks ----
    std::vector<uint32_t*> chunks;
    chunks.reserve(numChunks);
    for (size_t c = 0; c < numChunks; ++c) {
        uint32_t* ptr = nullptr;
        hipError_t err = hipMalloc(&ptr, chunkBytes);
        if (err == hipErrorOutOfMemory) {
            hipGetLastError();  // clear it; we simply hit the ceiling
            fprintf(stderr, "[pid %d] OOM after %zu chunks\n", workerPid(), c);
            break;
        }
        HIP_CHECK(err);
        chunks.push_back(ptr);
    }

    if (chunks.empty()) {
        fprintf(stderr, "[pid %d id %d] FAILED: no VRAM allocated (OOM)\n",
                workerPid(), id);
        return 1;
    }

    const size_t allocatedBytes = chunks.size() * chunkBytes;
    const size_t minBytes = (totalBytes * 9) / 10;  // fail if <90% of request
    if (allocatedBytes < minBytes) {
        fprintf(stderr,
                "[pid %d id %d] FAILED: allocated %.2f GiB < requested %.2f GiB (%.0f%%)\n",
                workerPid(), id,
                allocatedBytes / (1024.0 * 1024.0 * 1024.0),
                totalBytes / (1024.0 * 1024.0 * 1024.0),
                100.0 * allocatedBytes / totalBytes);
        for (auto* ptr : chunks) HIP_CHECK(hipFree(ptr));
        return 1;
    }

    // Launch config derived from the hardware, not magic numbers.
    int block = props.maxThreadsPerBlock >= 256 ? 256 : props.maxThreadsPerBlock;
    int grid  = props.multiProcessorCount * 8;

    // ---- Fill every chunk with its unique pattern ----
    for (auto* ptr : chunks)
        HIP_LAUNCH(fillKernel, grid, block, ptr, elemsPerChunk, seed);
    HIP_CHECK(hipDeviceSynchronize());

    // ---- Barrier: wait for all workers before hammering the GPU together ----
    if (!barrierWait(barrierDir, id, nprocs)) {
        for (auto* ptr : chunks) HIP_CHECK(hipFree(ptr));
        return 1;
    }

    // ---- Stress: run compute across all chunks ----
    auto t0 = std::chrono::steady_clock::now();
    for (auto* ptr : chunks)
        HIP_LAUNCH(stressKernel, grid, block, ptr, elemsPerChunk, iters);
    HIP_CHECK(hipDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();

    // ---- Verify: any mismatch means the memory didn't hold under load ----
    unsigned long long* dErr = nullptr;
    HIP_CHECK(hipMalloc(&dErr, sizeof(*dErr)));
    HIP_CHECK(hipMemset(dErr, 0, sizeof(*dErr)));
    for (auto* ptr : chunks)
        HIP_LAUNCH(verifyKernel, grid, block, ptr, elemsPerChunk, seed, iters, dErr);
    HIP_CHECK(hipDeviceSynchronize());

    unsigned long long hErr = 0;
    HIP_CHECK(hipMemcpy(&hErr, dErr, sizeof(hErr), hipMemcpyDeviceToHost));

    double secs = std::chrono::duration<double>(t1 - t0).count();
    printf("[pid %d id %d] compute %.2fs, mismatches=%llu\n",
           workerPid(), id, secs, hErr);

    // ---- Cleanup: free everything we allocated ----
    for (auto* ptr : chunks) HIP_CHECK(hipFree(ptr));
    HIP_CHECK(hipFree(dErr));

    if (hErr != 0) {
        fprintf(stderr, "[pid %d id %d] CORRUPTION DETECTED (%llu mismatches)\n",
                workerPid(), id, hErr);
        return 1;   // orchestrator treats nonzero as failure
    }
    printf("[pid %d id %d] PASS\n", workerPid(), id);
    return 0;
}

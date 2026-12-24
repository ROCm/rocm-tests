// Tenant A: managed memory larger than this partition's HBM, migrated by
// touching every element from the CPU and then from the GPU.
//
// Protocol lines on stdout (the runner greps these):
//   DEVICE_BDF=<pci>
//   FREE_BYTES=<n> TOTAL_BYTES=<n> ALLOC_BYTES=<n>
//   CYCLE <k> cpu_mismatches=<n> gpu_mismatches=<n>
//   PASS tenant_a cycles=<n>
//   FAIL tenant_a ...
//
// Exit 0: every cycle matched. Exit 1: data mismatch. Exit 2: setup/HIP error.
#include <hip/hip_runtime.h>

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#define HIP_CHECK(cmd)                                                         \
    do {                                                                       \
        hipError_t _e = (cmd);                                                 \
        if (_e != hipSuccess) {                                                \
            std::fprintf(stderr, "[tenant_a] HIP error %s (%d) at %s:%d\n",    \
                         hipGetErrorString(_e), (int)_e, __FILE__, __LINE__);  \
            std::exit(2);                                                      \
        }                                                                      \
    } while (0)

// generation changes on every handoff. A stale copy of an older generation fails the check.
__host__ __device__ inline uint32_t pattern_at(uint64_t i, uint32_t generation) {
    return static_cast<uint32_t>(i * 0x9E3779B1ull) ^ 0xA5A5A5A5u ^ (generation * 0x85EBCA6Bu);
}

__global__ void fill_kernel(uint32_t* buf, uint64_t n, uint32_t generation) {
    uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride)
        buf[i] = pattern_at(i, generation);
}

__global__ void verify_kernel(uint32_t* buf, uint64_t n, uint32_t expect_gen, uint32_t write_gen,
                              unsigned long long* mismatches) {
    uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    unsigned long long local = 0;
    for (; i < n; i += stride) {
        if (buf[i] != pattern_at(i, expect_gen))
            local++;
        buf[i] = pattern_at(i, write_gen);
    }
    if (local)
        atomicAdd(mismatches, local);
}

static void usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s [--cycles N] [--oversubscribe F] [--report-size]\n"
                 "  Allocates F times this partition's HBM as hipMallocManaged\n"
                 "  and checks the pattern after each CPU touch and GPU touch.\n",
                 argv0);
}

static bool arg_is(int argc, char** argv, const char* name) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], name) == 0)
            return true;
    return false;
}

static const char* arg_val(int argc, char** argv, const char* name, const char* fallback) {
    for (int i = 1; i < argc - 1; ++i)
        if (std::strcmp(argv[i], name) == 0)
            return argv[i + 1];
    return fallback;
}

static void launch_bounds(uint64_t n, dim3* grid, dim3* block) {
    *block = dim3(256);
    uint64_t blocks = (n + 255) / 256;
    if (blocks > 2048)
        blocks = 2048;
    if (blocks < 1)
        blocks = 1;
    *grid = dim3(static_cast<unsigned>(blocks));
}

static unsigned long long cpu_touch(uint32_t* buf, uint64_t n, uint32_t expect_gen, uint32_t write_gen) {
    unsigned long long mismatches = 0;
    for (uint64_t i = 0; i < n; ++i) {
        if (buf[i] != pattern_at(i, expect_gen))
            mismatches++;
        buf[i] = pattern_at(i, write_gen);
    }
    return mismatches;
}

int main(int argc, char** argv) {
    if (arg_is(argc, argv, "-h") || arg_is(argc, argv, "--help")) {
        usage(argv[0]);
        return 0;
    }

    int cycles = std::atoi(arg_val(argc, argv, "--cycles", "2"));
    double factor = std::atof(arg_val(argc, argv, "--oversubscribe", "1.5"));
    bool report_only = arg_is(argc, argv, "--report-size");
    if (cycles < 1 || factor <= 1.0) {
        std::fprintf(stderr, "[tenant_a] --cycles must be >= 1 and --oversubscribe must be > 1\n");
        return 2;
    }

    HIP_CHECK(hipSetDevice(0));
    char bdf[64] = {0};
    HIP_CHECK(hipDeviceGetPCIBusId(bdf, sizeof(bdf), 0));
    size_t free_b = 0, total_b = 0;
    HIP_CHECK(hipMemGetInfo(&free_b, &total_b));

    size_t alloc = static_cast<size_t>(static_cast<double>(total_b) * factor);
    const size_t align = 2u << 20;
    alloc = (alloc / align) * align;
    if (alloc <= total_b) {
        std::fprintf(stderr, "[tenant_a] allocation %zu does not exceed partition HBM %zu\n",
                     alloc, total_b);
        return 2;
    }

    std::printf("DEVICE_BDF=%s\n", bdf);
    std::printf("FREE_BYTES=%zu TOTAL_BYTES=%zu ALLOC_BYTES=%zu\n", free_b, total_b, alloc);
    std::fflush(stdout);
    if (report_only)
        return 0;

    uint32_t* buf = nullptr;
    hipError_t alloc_err = hipMallocManaged(reinterpret_cast<void**>(&buf), alloc, hipMemAttachGlobal);
    if (alloc_err != hipSuccess) {
        std::fprintf(stderr, "[tenant_a] hipMallocManaged(%zu) failed: %s (%d)\n",
                     alloc, hipGetErrorString(alloc_err), (int)alloc_err);
        return 2;
    }

    uint64_t n = alloc / sizeof(uint32_t);
    dim3 grid, block;
    launch_bounds(n, &grid, &block);
    // GPU writes generation 0. Each later handoff must observe that generation and publish the next one.
    const uint32_t initial_gen = 0;
    fill_kernel<<<grid, block>>>(buf, n, initial_gen);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipDeviceSynchronize());

    unsigned long long* d_mis = nullptr;
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_mis), sizeof(unsigned long long)));

    uint32_t resident = initial_gen;
    for (int c = 1; c <= cycles; ++c) {
        uint32_t cpu_expect = resident;
        uint32_t cpu_write = resident + 1;
        unsigned long long cpu_mis = cpu_touch(buf, n, cpu_expect, cpu_write);
        resident = cpu_write;

        uint32_t gpu_expect = resident;
        uint32_t gpu_write = resident + 1;
        HIP_CHECK(hipMemset(d_mis, 0, sizeof(unsigned long long)));
        verify_kernel<<<grid, block>>>(buf, n, gpu_expect, gpu_write, d_mis);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        unsigned long long gpu_mis = 0;
        HIP_CHECK(hipMemcpy(&gpu_mis, d_mis, sizeof(gpu_mis), hipMemcpyDeviceToHost));
        resident = gpu_write;

        std::printf("CYCLE %d cpu_mismatches=%llu gpu_mismatches=%llu cpu_gen=%u->%u gpu_gen=%u->%u\n",
                    c, cpu_mis, gpu_mis, cpu_expect, cpu_write, gpu_expect, gpu_write);
        std::fflush(stdout);
        if (cpu_mis != 0 || gpu_mis != 0) {
            std::printf("FAIL tenant_a cycle=%d cpu_mismatches=%llu gpu_mismatches=%llu\n",
                        c, cpu_mis, gpu_mis);
            std::fflush(stdout);
            hipFree(d_mis);
            hipFree(buf);
            return 1;
        }
    }

    hipFree(d_mis);
    hipFree(buf);
    std::printf("PASS tenant_a cycles=%d\n", cycles);
    std::fflush(stdout);
    return 0;
}

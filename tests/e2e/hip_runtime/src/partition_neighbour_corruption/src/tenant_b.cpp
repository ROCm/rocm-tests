// Tenant B: device-only sentinel plus a continuous GEMM on a separate buffer.
// The sentinel is checked every iteration. A and B are filled with 1, so every
// C element must be exactly kGemmN. That result is checked after every GEMM
// and again at shutdown. SIGTERM finishes the current iteration, checks once
// more, and exits 0 only when both the sentinel and C are intact.
//
// Protocol lines on stdout:
//   DEVICE index=<i> bdf=<pci> cus=<n> mem_mb=<n> arch=<name>
//   DEVICE_BDF=<pci>
//   SENTINEL_BYTES=<n>
//   HEARTBEAT iter=<n> mismatches=<n> gemm_mismatches=<n>
//   PASS tenant_b iter=<n> mismatches=0 gemm_mismatches=0
//   FAIL tenant_b ...
#include <hip/hip_runtime.h>

#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>

#define HIP_CHECK(cmd)                                                         \
    do {                                                                       \
        hipError_t _e = (cmd);                                                 \
        if (_e != hipSuccess) {                                                \
            std::fprintf(stderr, "[tenant_b] HIP error %s (%d) at %s:%d\n",    \
                         hipGetErrorString(_e), (int)_e, __FILE__, __LINE__);  \
            std::exit(2);                                                      \
        }                                                                      \
    } while (0)

static volatile sig_atomic_t g_stop = 0;
static void on_stop(int) { g_stop = 1; }

static constexpr uint32_t kPattern = 0xB0B0B0B0u;
static constexpr int kGemmN = 256;

__global__ void fill_pattern_kernel(uint32_t* buf, uint64_t n, uint32_t pattern) {
    uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride)
        buf[i] = pattern;
}

__global__ void verify_pattern_kernel(const uint32_t* buf, uint64_t n, uint32_t pattern,
                                      unsigned long long* mismatches) {
    uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    unsigned long long local = 0;
    for (; i < n; i += stride) {
        if (buf[i] != pattern)
            local++;
    }
    if (local)
        atomicAdd(mismatches, local);
}

__global__ void fill_float_kernel(float* buf, uint64_t n, float value) {
    uint64_t i = blockIdx.x * static_cast<uint64_t>(blockDim.x) + threadIdx.x;
    uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride)
        buf[i] = value;
}

// One output element per thread. Workspace is separate from the sentinel.
__global__ void gemm_kernel(const float* A, const float* B, float* C, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n)
        return;
    float acc = 0.f;
    for (int k = 0; k < n; ++k)
        acc += A[static_cast<size_t>(row) * n + k] * B[static_cast<size_t>(k) * n + col];
    C[static_cast<size_t>(row) * n + col] = acc;
}

// A and B are all ones, so each output is exactly n. n <= 2^24 keeps that sum exact in fp32.
__global__ void verify_gemm_kernel(const float* C, int n, float expected,
                                   unsigned long long* mismatches) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n)
        return;
    float got = C[static_cast<size_t>(row) * n + col];
    if (got != expected)
        atomicAdd(mismatches, 1ull);
}

static void usage(const char* argv0) {
    std::fprintf(stderr,
                 "Usage: %s [--mode list_devices|run] [--sentinel-mb N] [--heartbeat PATH]\n",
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

static void write_heartbeat(const std::string& path, uint64_t iter,
                            unsigned long long mismatches, unsigned long long gemm_mismatches) {
    if (path.empty())
        return;
    std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "w");
    if (!f)
        return;
    std::fprintf(f, "ok pid=%d iter=%llu mismatches=%llu gemm_mismatches=%llu\n",
                 getpid(), (unsigned long long)iter, mismatches, gemm_mismatches);
    std::fclose(f);
    std::rename(tmp.c_str(), path.c_str());
}

static int list_devices() {
    int device_count = 0;
    HIP_CHECK(hipGetDeviceCount(&device_count));
    for (int i = 0; i < device_count; ++i) {
        char bdf[64] = {0};
        HIP_CHECK(hipDeviceGetPCIBusId(bdf, sizeof(bdf), i));
        hipDeviceProp_t props{};
        HIP_CHECK(hipGetDeviceProperties(&props, i));
        std::printf("DEVICE index=%d bdf=%s cus=%d mem_mb=%zu arch=%s\n",
                    i, bdf, props.multiProcessorCount,
                    props.totalGlobalMem / (1024 * 1024), props.gcnArchName);
    }
    std::fflush(stdout);
    return 0;
}

static void launch_1d(uint64_t n, dim3* grid, dim3* block) {
    *block = dim3(256);
    uint64_t blocks = (n + 255) / 256;
    if (blocks > 2048)
        blocks = 2048;
    if (blocks < 1)
        blocks = 1;
    *grid = dim3(static_cast<unsigned>(blocks));
}

int main(int argc, char** argv) {
    if (arg_is(argc, argv, "-h") || arg_is(argc, argv, "--help")) {
        usage(argv[0]);
        return 0;
    }

    const char* mode = arg_val(argc, argv, "--mode", "run");
    if (std::strcmp(mode, "list_devices") == 0)
        return list_devices();
    if (std::strcmp(mode, "run") != 0) {
        std::fprintf(stderr, "[tenant_b] unknown mode '%s'\n", mode);
        return 2;
    }

    long sentinel_mb = std::atol(arg_val(argc, argv, "--sentinel-mb", "2048"));
    std::string hb_path = arg_val(argc, argv, "--heartbeat", "");
    if (sentinel_mb < 1) {
        std::fprintf(stderr, "[tenant_b] --sentinel-mb must be >= 1\n");
        return 2;
    }

    struct sigaction sa {};
    sa.sa_handler = on_stop;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGINT, &sa, nullptr);

    HIP_CHECK(hipSetDevice(0));
    char bdf[64] = {0};
    HIP_CHECK(hipDeviceGetPCIBusId(bdf, sizeof(bdf), 0));
    size_t free_b = 0, total_b = 0;
    HIP_CHECK(hipMemGetInfo(&free_b, &total_b));

    size_t sentinel = static_cast<size_t>(sentinel_mb) << 20;
    size_t cap = free_b / 2;
    if (sentinel > cap)
        sentinel = cap;
    const size_t align = 2u << 20;
    sentinel = (sentinel / align) * align;
    if (sentinel < align) {
        std::fprintf(stderr, "[tenant_b] partition free memory %zu is too small for a sentinel\n",
                     free_b);
        return 2;
    }

    std::printf("DEVICE_BDF=%s\n", bdf);
    std::printf("SENTINEL_BYTES=%zu\n", sentinel);
    std::fflush(stdout);

    uint32_t* sentinel_buf = nullptr;
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&sentinel_buf), sentinel));
    uint64_t n = sentinel / sizeof(uint32_t);
    dim3 grid, block;
    launch_1d(n, &grid, &block);
    fill_pattern_kernel<<<grid, block>>>(sentinel_buf, n, kPattern);
    HIP_CHECK(hipDeviceSynchronize());

    unsigned long long* d_mis = nullptr;
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&d_mis), sizeof(unsigned long long)));

    const size_t gemm_elems = static_cast<size_t>(kGemmN) * kGemmN;
    float *A = nullptr, *B = nullptr, *C = nullptr;
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&A), gemm_elems * sizeof(float)));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&B), gemm_elems * sizeof(float)));
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&C), gemm_elems * sizeof(float)));
    dim3 fgrid, fblock;
    launch_1d(gemm_elems, &fgrid, &fblock);
    fill_float_kernel<<<fgrid, fblock>>>(A, gemm_elems, 1.0f);
    fill_float_kernel<<<fgrid, fblock>>>(B, gemm_elems, 1.0f);
    HIP_CHECK(hipDeviceSynchronize());

    dim3 gemm_block(16, 16);
    dim3 gemm_grid((kGemmN + 15) / 16, (kGemmN + 15) / 16);

    const float gemm_expect = static_cast<float>(kGemmN);

    auto check_sentinel = [&]() -> unsigned long long {
        HIP_CHECK(hipMemset(d_mis, 0, sizeof(unsigned long long)));
        verify_pattern_kernel<<<grid, block>>>(sentinel_buf, n, kPattern, d_mis);
        HIP_CHECK(hipDeviceSynchronize());
        unsigned long long mismatches = 0;
        HIP_CHECK(hipMemcpy(&mismatches, d_mis, sizeof(mismatches), hipMemcpyDeviceToHost));
        return mismatches;
    };

    auto check_gemm = [&]() -> unsigned long long {
        HIP_CHECK(hipMemset(d_mis, 0, sizeof(unsigned long long)));
        verify_gemm_kernel<<<gemm_grid, gemm_block>>>(C, kGemmN, gemm_expect, d_mis);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        unsigned long long bad = 0;
        HIP_CHECK(hipMemcpy(&bad, d_mis, sizeof(bad), hipMemcpyDeviceToHost));
        return bad;
    };

    auto release = [&]() {
        hipFree(A);
        hipFree(B);
        hipFree(C);
        hipFree(d_mis);
        hipFree(sentinel_buf);
        A = B = C = nullptr;
        d_mis = nullptr;
        sentinel_buf = nullptr;
    };

    uint64_t iter = 0;
    unsigned long long mismatches = 0;
    unsigned long long gemm_bad = 0;
    bool gemm_ran = false;
    while (!g_stop) {
        mismatches = check_sentinel();
        iter++;
        if (mismatches != 0) {
            std::printf("HEARTBEAT iter=%llu mismatches=%llu gemm_mismatches=%llu\n",
                        (unsigned long long)iter, mismatches, gemm_bad);
            std::fflush(stdout);
            write_heartbeat(hb_path, iter, mismatches, gemm_bad);
            std::printf("FAIL tenant_b iter=%llu mismatches=%llu gemm_mismatches=%llu\n",
                        (unsigned long long)iter, mismatches, gemm_bad);
            std::fflush(stdout);
            release();
            return 1;
        }
        gemm_kernel<<<gemm_grid, gemm_block>>>(A, B, C, kGemmN);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipDeviceSynchronize());
        gemm_ran = true;
        gemm_bad = check_gemm();
        std::printf("HEARTBEAT iter=%llu mismatches=%llu gemm_mismatches=%llu\n",
                    (unsigned long long)iter, mismatches, gemm_bad);
        std::fflush(stdout);
        write_heartbeat(hb_path, iter, mismatches, gemm_bad);
        if (gemm_bad != 0) {
            std::printf("FAIL tenant_b iter=%llu mismatches=%llu gemm_mismatches=%llu\n",
                        (unsigned long long)iter, mismatches, gemm_bad);
            std::fflush(stdout);
            release();
            return 1;
        }
    }

    mismatches = check_sentinel();
    if (gemm_ran)
        gemm_bad = check_gemm();
    if (mismatches != 0 || gemm_bad != 0) {
        std::printf("FAIL tenant_b iter=%llu mismatches=%llu gemm_mismatches=%llu\n",
                    (unsigned long long)iter, mismatches, gemm_bad);
        std::fflush(stdout);
        release();
        return 1;
    }
    std::printf("PASS tenant_b iter=%llu mismatches=0 gemm_mismatches=0\n",
                (unsigned long long)iter);
    std::fflush(stdout);
    release();
    return 0;
}

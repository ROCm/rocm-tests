// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// gpu_nfs_test -- moves GPU-generated data through files on an NFS mount and verifies it on the GPU.
//
// One host thread per GPU; all GPUs run in parallel.
//
//   roundtrip  GPU N fills a buffer with a kernel, writes it to <dir>/<tag>.N.bin and fsyncs, reads the file back
//              with O_DIRECT (bypassing the NFS client page cache, so the data comes back over the NFS transport),
//              verifies it with a second kernel, then deletes the file.
//   write      GPU N writes <dir>/<tag>.N.bin and keeps it.
//   verify     Reads <dir>/<tag>.K.bin for K = 0 .. files-1 with O_DIRECT, spreading the files over the GPUs, and
//              verifies each one on a GPU.
//
// The data pattern depends only on the tag and the file index, so a file written on one node can be verified by any
// GPU on any other node that mounts the same export.
//
// Usage:       gpu_nfs_test <roundtrip|write|verify> <dir> [--tag T] [--size-mb N] [--files K]
// Exit status: 0 every file passed, 1 any failure, 2 usage error.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define HIP_TRY(expr, msg)                                                                   \
    do {                                                                                     \
        hipError_t e_ = (expr);                                                              \
        if (e_ != hipSuccess) {                                                              \
            snprintf((msg), sizeof(msg), "%s failed: %s", #expr, hipGetErrorString(e_));     \
            return false;                                                                    \
        }                                                                                    \
    } while (0)

static constexpr size_t kAlign = 4096; // O_DIRECT buffer, offset and size alignment

__device__ __host__ inline uint32_t pattern(uint64_t i, uint32_t seed)
{
    uint64_t x = (i + 1) * 0x9E3779B97F4A7C15ull ^ seed;
    x ^= x >> 31;
    return static_cast<uint32_t>(x * 0xBF58476D1CE4E5B9ull >> 32);
}

__global__ void fill(uint32_t *buf, uint64_t n, uint32_t seed)
{
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        buf[i] = pattern(i, seed);
}

__global__ void verify(const uint32_t *buf, uint64_t n, uint32_t seed, unsigned long long *bad)
{
    unsigned long long local = 0;
    for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n; i += (uint64_t)gridDim.x * blockDim.x)
        local += (buf[i] != pattern(i, seed));
    if (local)
        atomicAdd(bad, local);
}

enum class Mode { RoundTrip, Write, Verify };

struct Options {
    Mode        mode;
    const char *mode_name;
    std::string dir;
    std::string tag   = "gpu_nfs_test";
    size_t      bytes = 256ull << 20;
    int         files = 0;
};

struct FileResult {
    int    gpu       = -1;
    bool   ok        = false;
    double write_mbs = 0;
    double read_mbs  = 0;
    char   msg[256]  = "";
};

struct Gpu {
    uint32_t           *d_buf = nullptr;
    unsigned long long *d_bad = nullptr;
    void               *h_buf = nullptr;
    size_t              bytes = 0;
};

static uint32_t file_seed(const std::string &tag, int file)
{
    uint32_t h = 2166136261u; // FNV-1a
    for (unsigned char c : tag)
        h = (h ^ c) * 16777619u;
    return h ^ (static_cast<uint32_t>(file) * 0x9E3779B1u);
}

static std::string file_path(const Options &o, int file)
{
    return o.dir + "/" + o.tag + "." + std::to_string(file) + ".bin";
}

static double mb_per_s(size_t bytes, std::chrono::steady_clock::time_point t0)
{
    return bytes / 1e6 / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

static bool full_io(bool is_write, int fd, void *buf, size_t size, char *msg, size_t msglen)
{
    size_t done = 0;
    while (done < size) {
        ssize_t n = is_write ? pwrite(fd, static_cast<char *>(buf) + done, size - done, done)
                             : pread(fd, static_cast<char *>(buf) + done, size - done, done);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0) {
            snprintf(msg, msglen, "%s at offset %zu: %s", is_write ? "write" : "read", done,
                     n == 0 ? "unexpected EOF" : strerror(errno));
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

static bool write_file(Gpu &g, const std::string &path, uint32_t seed, FileResult &r)
{
    fill<<<1024, 256>>>(g.d_buf, g.bytes / sizeof(uint32_t), seed);
    HIP_TRY(hipGetLastError(), r.msg);
    HIP_TRY(hipMemcpy(g.h_buf, g.d_buf, g.bytes, hipMemcpyDeviceToHost), r.msg);

    int fd = open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0) {
        snprintf(r.msg, sizeof(r.msg), "open %s: %s", path.c_str(), strerror(errno));
        return false;
    }
    auto t0 = std::chrono::steady_clock::now();
    bool ok = full_io(true, fd, g.h_buf, g.bytes, r.msg, sizeof(r.msg));
    if (ok && fsync(fd) != 0) {
        snprintf(r.msg, sizeof(r.msg), "fsync %s: %s", path.c_str(), strerror(errno));
        ok = false;
    }
    r.write_mbs = mb_per_s(g.bytes, t0);
    // NFS can report a deferred write error only at close.
    if (close(fd) != 0 && ok) {
        snprintf(r.msg, sizeof(r.msg), "close %s: %s", path.c_str(), strerror(errno));
        ok = false;
    }
    return ok;
}

static bool verify_file(Gpu &g, const std::string &path, uint32_t seed, FileResult &r)
{
    memset(g.h_buf, 0, g.bytes);
    HIP_TRY(hipMemset(g.d_buf, 0, g.bytes), r.msg);
    HIP_TRY(hipMemset(g.d_bad, 0, sizeof(*g.d_bad)), r.msg);

    int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) {
        snprintf(r.msg, sizeof(r.msg), "open(O_DIRECT) %s: %s", path.c_str(), strerror(errno));
        return false;
    }
    struct stat st {};
    if (fstat(fd, &st) != 0 || static_cast<size_t>(st.st_size) != g.bytes) {
        snprintf(r.msg, sizeof(r.msg), "%s is %lld bytes, expected %zu", path.c_str(),
                 static_cast<long long>(st.st_size), g.bytes);
        close(fd);
        return false;
    }
    auto t0 = std::chrono::steady_clock::now();
    bool ok = full_io(false, fd, g.h_buf, g.bytes, r.msg, sizeof(r.msg));
    r.read_mbs = mb_per_s(g.bytes, t0);
    close(fd);
    if (!ok)
        return false;

    const uint64_t n = g.bytes / sizeof(uint32_t);
    HIP_TRY(hipMemcpy(g.d_buf, g.h_buf, g.bytes, hipMemcpyHostToDevice), r.msg);
    verify<<<1024, 256>>>(g.d_buf, n, seed, g.d_bad);
    HIP_TRY(hipGetLastError(), r.msg);
    unsigned long long bad = 0;
    HIP_TRY(hipMemcpy(&bad, g.d_bad, sizeof(bad), hipMemcpyDeviceToHost), r.msg);
    if (bad) {
        snprintf(r.msg, sizeof(r.msg), "%llu of %llu words mismatched after the NFS round trip", bad,
                 static_cast<unsigned long long>(n));
        return false;
    }
    return true;
}

static bool setup_gpu(int dev, size_t bytes, Gpu &g, std::string &name, char (&msg)[256])
{
    HIP_TRY(hipSetDevice(dev), msg);
    hipDeviceProp_t prop;
    HIP_TRY(hipGetDeviceProperties(&prop, dev), msg);
    name    = prop.name;
    g.bytes = bytes;
    HIP_TRY(hipMalloc(&g.d_buf, bytes), msg);
    HIP_TRY(hipMalloc(&g.d_bad, sizeof(*g.d_bad)), msg);
    if (posix_memalign(&g.h_buf, kAlign, bytes) != 0) {
        g.h_buf = nullptr;
        snprintf(msg, sizeof(msg), "posix_memalign(%zu) failed", bytes);
        return false;
    }
    HIP_TRY(hipHostRegister(g.h_buf, bytes, hipHostRegisterDefault), msg);
    return true;
}

static void release_gpu(Gpu &g)
{
    if (g.h_buf) {
        (void)hipHostUnregister(g.h_buf);
        free(g.h_buf);
    }
    (void)hipFree(g.d_buf);
    (void)hipFree(g.d_bad);
}

static void run_gpu(int dev, int ngpu, const Options &o, std::vector<FileResult> &results, std::string &name)
{
    Gpu  g;
    char msg[256] = "";
    bool ready    = setup_gpu(dev, o.bytes, g, name, msg);
    for (int k = dev; k < static_cast<int>(results.size()); k += ngpu) {
        FileResult &r = results[k];
        r.gpu         = dev;
        if (!ready) {
            snprintf(r.msg, sizeof(r.msg), "%s", msg);
            continue;
        }
        const std::string path = file_path(o, k);
        const uint32_t    seed = file_seed(o.tag, k);
        switch (o.mode) {
        case Mode::RoundTrip:
            r.ok = write_file(g, path, seed, r) && verify_file(g, path, seed, r);
            unlink(path.c_str());
            break;
        case Mode::Write:
            r.ok = write_file(g, path, seed, r);
            break;
        case Mode::Verify:
            r.ok = verify_file(g, path, seed, r);
            break;
        }
    }
    release_gpu(g);
}

static int usage(const char *prog)
{
    fprintf(stderr, "Usage: %s <roundtrip|write|verify> <dir> [--tag T] [--size-mb N] [--files K]\n", prog);
    return 2;
}

static bool parse_args(int argc, char **argv, Options &o)
{
    if (argc < 3)
        return false;
    o.mode_name = argv[1];
    if (!strcmp(argv[1], "roundtrip"))
        o.mode = Mode::RoundTrip;
    else if (!strcmp(argv[1], "write"))
        o.mode = Mode::Write;
    else if (!strcmp(argv[1], "verify"))
        o.mode = Mode::Verify;
    else
        return false;
    o.dir = argv[2];
    for (int i = 3; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--tag"))
            o.tag = argv[i + 1];
        else if (!strcmp(argv[i], "--size-mb"))
            o.bytes = (strtoull(argv[i + 1], nullptr, 10) << 20) / kAlign * kAlign;
        else if (!strcmp(argv[i], "--files"))
            o.files = atoi(argv[i + 1]);
        else
            return false;
    }
    if ((argc - 3) % 2 != 0 || o.bytes == 0 || o.tag.empty())
        return false;
    // The tag becomes part of a file name.
    for (char c : o.tag)
        if (!isalnum(static_cast<unsigned char>(c)) && c != '_' && c != '-' && c != '.')
            return false;
    return o.mode != Mode::Verify || o.files > 0;
}

int main(int argc, char **argv)
{
    Options o;
    if (!parse_args(argc, argv, o))
        return usage(argv[0]);

    int        ngpu = 0;
    hipError_t e    = hipGetDeviceCount(&ngpu);
    if (e != hipSuccess || ngpu == 0) {
        printf("RESULT: FAIL no HIP devices (%s)\n", hipGetErrorString(e));
        return 1;
    }
    const int nfiles = o.mode == Mode::Verify ? o.files : ngpu;
    printf("mode=%s dir=%s tag=%s size_mb=%zu gpus=%d files=%d\n", o.mode_name, o.dir.c_str(), o.tag.c_str(),
           o.bytes >> 20, ngpu, nfiles);
    fflush(stdout);

    std::vector<FileResult>  results(nfiles);
    std::vector<std::string> names(ngpu);
    std::vector<std::thread> threads;
    for (int d = 0; d < std::min(ngpu, nfiles); ++d)
        threads.emplace_back(run_gpu, d, ngpu, std::cref(o), std::ref(results), std::ref(names[d]));
    for (auto &t : threads)
        t.join();

    int passed = 0;
    for (int k = 0; k < nfiles; ++k) {
        const FileResult &r = results[k];
        printf("file %d gpu %d %-22s %s", k, r.gpu, r.gpu >= 0 ? names[r.gpu].c_str() : "?", r.ok ? "PASS" : "FAIL");
        if (r.ok && r.write_mbs > 0)
            printf("  write %8.1f MB/s", r.write_mbs);
        if (r.ok && r.read_mbs > 0)
            printf("  read %8.1f MB/s", r.read_mbs);
        if (!r.ok)
            printf("  %s", r.msg);
        printf("\n");
        passed += r.ok;
    }
    printf("RESULT: %s %d/%d files passed\n", passed == nfiles ? "PASS" : "FAIL", passed, nfiles);
    return passed == nfiles ? 0 : 1;
}

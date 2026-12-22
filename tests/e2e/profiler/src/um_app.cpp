// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Unified memory on one GPU: the CPU and a GPU kernel take turns on one buffer.
//   um_app <malloc|managed|prefetch> <MiB> <rounds> [realloc]
// malloc: system allocator memory used directly by the GPU (needs XNACK, HSA_XNACK=1); managed: hipMallocManaged;
// prefetch: hipMallocManaged with hipMemPrefetchAsync to the GPU before each kernel and back to the CPU after it.
// Each round the CPU writes every element, the GPU adds 1 to every element, the CPU reads them back; with realloc the
// buffer is freed and allocated again every round, so each round maps new ranges (with XNACK one handled GPU fault per
// 2 MiB range). At the end the
// process reads its own KFD counters (faults, page_in, page_out summed over GPUs) from /sys/class/kfd/kfd/proc/<pid>.
// Prints: UM mode=<m> mib=<n> rounds=<r> ok=<0|1> wall_ms=<t> kfd_faults=<f> kfd_page_in=<i> kfd_page_out=<o> kfd_readable=<0|1>
// (kfd_readable=0: the process's KFD counters could not be read, so the three counters are not measurements).
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>
#include <unistd.h>

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        hipError_t e_ = (x);                                                                       \
        if(e_ != hipSuccess) { fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(1); } \
    } while(0)

__global__ void add_one(int* a, size_t n)
{
    for(size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) a[i] += 1;
}

static int g_kfd_readable = 1;

static unsigned long long kfd_counter(const char* name)
{
    unsigned long long sum = 0;
    std::string base = "/sys/class/kfd/kfd/proc/" + std::to_string(getpid());
    DIR* d = opendir(base.c_str());
    if(!d)
    {
        g_kfd_readable = 0;
        return 0;
    }
    int read_ok = 0;
    while(dirent* e = readdir(d))
    {
        if(strncmp(e->d_name, "counters_", 9) != 0) continue;
        FILE* f = fopen((base + "/" + e->d_name + "/" + name).c_str(), "r");
        if(!f) continue;
        unsigned long long v = 0;
        if(fscanf(f, "%llu", &v) == 1) sum += v, read_ok = 1;
        fclose(f);
    }
    if(!read_ok) g_kfd_readable = 0;
    closedir(d);
    return sum;
}

int main(int argc, char** argv)
{
    const char* mode = argc > 1 ? argv[1] : "managed";
    size_t mib = argc > 2 ? atol(argv[2]) : 1024, rounds = argc > 3 ? atol(argv[3]) : 20;
    size_t n = mib * (1 << 20) / sizeof(int);
    int* a = nullptr;
    bool sys = !strcmp(mode, "malloc"), pre = !strcmp(mode, "prefetch"), realloc_each = argc > 4 && !strcmp(argv[4], "realloc");
    auto alloc = [&]() {
        if(sys)
        {
            a = static_cast<int*>(aligned_alloc(2 << 20, n * sizeof(int)));
            if(!a) { fprintf(stderr, "aligned_alloc of %zu MiB failed\n", mib); exit(1); }
        }
        else CHECK(hipMallocManaged(&a, n * sizeof(int)));
    };
    auto release = [&]() {
        if(sys) free(a);
        else CHECK(hipFree(a));
    };
    alloc();
    int dev = 0;
    CHECK(hipGetDevice(&dev));
    hipStream_t s;
    CHECK(hipStreamCreate(&s));
    bool ok = true;
    auto t0 = std::chrono::steady_clock::now();
    for(size_t r = 0; r < rounds; ++r)
    {
        for(size_t i = 0; i < n; ++i) a[i] = int(i + r);
        if(pre) CHECK(hipMemPrefetchAsync(a, n * sizeof(int), dev, s));
        add_one<<<1024, 256, 0, s>>>(a, n);
        CHECK(hipGetLastError());
        if(pre) CHECK(hipMemPrefetchAsync(a, n * sizeof(int), hipCpuDeviceId, s));
        CHECK(hipStreamSynchronize(s));
        for(size_t i = 0; i < n; i += 4093) ok = ok && a[i] == int(i + r + 1);
        if(realloc_each && r + 1 < rounds)
        {
            release();
            alloc();
        }
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    unsigned long long faults = kfd_counter("faults"), page_in = kfd_counter("page_in"), page_out = kfd_counter("page_out");
    printf("UM mode=%s%s mib=%zu rounds=%zu ok=%d wall_ms=%.1f kfd_faults=%llu kfd_page_in=%llu kfd_page_out=%llu kfd_readable=%d\n", mode,
           realloc_each ? "_realloc" : "", mib, rounds, (int) ok, ms, faults, page_in, page_out, g_kfd_readable);
    fflush(stdout);
    CHECK(hipStreamDestroy(s));
    release();
    return ok ? 0 : 2;
}

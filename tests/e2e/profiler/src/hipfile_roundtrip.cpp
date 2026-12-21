// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// hipFILE workload with known counts, for --hipfile-trace: <iters> rounds of GPU buffer -> file -> second GPU buffer,
// then a kernel compares both buffers. Compatibility mode (POSIX I/O) is allowed, so any local filesystem works.
//   hipfile_roundtrip <file> [iters] [MiB]
// Prints "EXPECT writes=<iters> reads=<iters> buf_registers=2 handle_registers=1 compare_kernels=<iters>" and
// "DONE ok=<1|0>".
#include <fcntl.h>
#include <hip/hip_runtime.h>
#include <hipfile.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>

#define HIPCHECK(x)                                                                                \
    do                                                                                             \
    {                                                                                              \
        hipError_t e_ = (x);                                                                       \
        if(e_ != hipSuccess)                                                                       \
        {                                                                                          \
            fprintf(stderr, "%s failed: %s\n", #x, hipGetErrorString(e_));                         \
            return 1;                                                                              \
        }                                                                                          \
    } while(0)
#define FILECHECK(x)                                                                               \
    do                                                                                             \
    {                                                                                              \
        hipFileError_t e_ = (x);                                                                   \
        if(e_.err != hipFileSuccess)                                                               \
        {                                                                                          \
            fprintf(stderr, "%s failed: %d (%s)\n", #x, static_cast<int>(e_.err),                  \
                    hipFileGetOpErrorString(e_.err));                                              \
            return 1;                                                                              \
        }                                                                                          \
    } while(0)

__global__ void fill(unsigned* p, size_t n, unsigned seed)
{
    for(size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        p[i] = unsigned(i) * 2654435761u + seed;
}

__global__ void compare(const unsigned* a, const unsigned* b, size_t n, unsigned* bad)
{
    for(size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        if(a[i] != b[i]) atomicAdd(bad, 1u);
}

int main(int argc, char** argv)
{
    if(argc < 2)
    {
        fprintf(stderr, "usage: %s <file> [iters] [MiB]\n", argv[0]);
        return 2;
    }
    const int    iters = argc > 2 ? atoi(argv[2]) : 8;
    const size_t bytes = (argc > 3 ? strtoull(argv[3], nullptr, 10) : 16) << 20;
    const size_t n     = bytes / sizeof(unsigned);
    unsigned *   src = nullptr, *dst = nullptr, *bad = nullptr;
    HIPCHECK(hipMalloc(&src, bytes));
    HIPCHECK(hipMalloc(&dst, bytes));
    HIPCHECK(hipMalloc(&bad, sizeof(unsigned)));
    FILECHECK(hipFileDriverOpen());
    int fd = open(argv[1], O_CREAT | O_RDWR | O_TRUNC, 0644);
    if(fd < 0)
    {
        perror("open");
        return 1;
    }
    hipFileDescr_t descr{};
    descr.type      = hipFileHandleTypeOpaqueFD;
    descr.handle.fd = fd;
    hipFileHandle_t fh{};
    FILECHECK(hipFileHandleRegister(&fh, &descr));
    FILECHECK(hipFileBufRegister(src, bytes, 0));
    FILECHECK(hipFileBufRegister(dst, bytes, 0));
    unsigned total_bad = 0;
    int      io_ok     = 1;
    for(int it = 0; it < iters; ++it)
    {
        hipLaunchKernelGGL(fill, dim3(512), dim3(256), 0, 0, src, n, 7u + it);
        HIPCHECK(hipGetLastError());
        HIPCHECK(hipMemset(dst, 0, bytes));
        HIPCHECK(hipMemset(bad, 0, sizeof(unsigned)));
        HIPCHECK(hipDeviceSynchronize());
        if(hipFileWrite(fh, src, bytes, 0, 0) != ssize_t(bytes)) io_ok = 0;
        if(hipFileRead(fh, dst, bytes, 0, 0) != ssize_t(bytes)) io_ok = 0;
        hipLaunchKernelGGL(compare, dim3(512), dim3(256), 0, 0, src, dst, n, bad);
        HIPCHECK(hipGetLastError());
        unsigned h = 0;
        HIPCHECK(hipMemcpy(&h, bad, sizeof(unsigned), hipMemcpyDeviceToHost));
        total_bad += h;
    }
    FILECHECK(hipFileBufDeregister(src));
    FILECHECK(hipFileBufDeregister(dst));
    hipFileHandleDeregister(fh);
    close(fd);
    unlink(argv[1]);
    (void) hipFileDriverClose();
    HIPCHECK(hipFree(src));
    HIPCHECK(hipFree(dst));
    HIPCHECK(hipFree(bad));
    printf("EXPECT writes=%d reads=%d buf_registers=2 handle_registers=1 compare_kernels=%d\n", iters, iters, iters);
    printf("DONE ok=%d io_ok=%d mismatches=%u\n", io_ok && total_bad == 0, io_ok, total_bad);
    return io_ok && total_bad == 0 ? 0 : 1;
}

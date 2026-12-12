// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Distributed 2D FFT with MPI: N x N single-precision complex grid, one slab of N/P rows per rank and GPU.
// One transform: batched row FFTs (rocFFT), transpose via MPI_Alltoall staged through pinned host buffers,
// batched row FFTs again.
//   mpirun -np P hpc_fft_mpi [n] [iters]
// The input is all ones, so the only nonzero output is n*n at the origin (rank 0, element 0).
// Rank 0 prints:
//   FFT ranks=<P> n=<n> iters=<k> ms_per_transform=<median over ranks of each rank's median>
//       skew_pct=<100 * (slowest - fastest) / fastest of the per-rank medians> check=<ok|bad>
#include <hip/hip_runtime.h>
#include <mpi.h>
#include <rocfft/rocfft.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x)                                                                                    \
    do                                                                                              \
    {                                                                                               \
        hipError_t e_ = (x);                                                                        \
        if(e_ != hipSuccess)                                                                        \
        {                                                                                           \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
            MPI_Abort(MPI_COMM_WORLD, 2);                                                           \
        }                                                                                           \
    } while(0)
#define FFTCHECK(x)                                                                                 \
    do                                                                                              \
    {                                                                                               \
        if((x) != rocfft_status_success)                                                            \
        {                                                                                           \
            std::fprintf(stderr, "rocFFT error at %s:%d\n", __FILE__, __LINE__);                   \
            MPI_Abort(MPI_COMM_WORLD, 3);                                                           \
        }                                                                                           \
    } while(0)

// send[q][i][jj] = data[i][q*b + jj] for rows i < b of this rank.
__global__ void pack(const float2* data, float2* send, int n, int b)
{
    size_t idx = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if(idx >= size_t(b) * n) return;
    int i = idx / n, col = idx % n, q = col / b, jj = col % b;
    send[(size_t(q) * b + i) * b + jj] = data[idx];
}

// out[jj][q*b + i] = recv[q][i][jj]: this rank now owns columns rank*b .. rank*b + b - 1 as rows.
__global__ void unpack(const float2* recv, float2* out, int n, int b)
{
    size_t idx = blockIdx.x * size_t(blockDim.x) + threadIdx.x;
    if(idx >= size_t(b) * n) return;
    int q = idx / (size_t(b) * b), rem = idx % (size_t(b) * b), i = rem / b, jj = rem % b;
    out[size_t(jj) * n + size_t(q) * b + i] = recv[idx];
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int rank = 0, P = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);
    const int n = argc > 1 ? std::atoi(argv[1]) : 8192, iters = argc > 2 ? std::atoi(argv[2]) : 20;
    if(n % P)
    {
        if(rank == 0) std::fprintf(stderr, "n must be a multiple of the rank count\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    const int b = n / P;
    int ndev = 0;
    CHECK(hipGetDeviceCount(&ndev));
    const char* lr = std::getenv("OMPI_COMM_WORLD_LOCAL_RANK");
    CHECK(hipSetDevice((lr ? std::atoi(lr) : rank) % ndev));

    const size_t elems = size_t(b) * n, bytes = elems * sizeof(float2);
    float2 *data, *send, *out;
    CHECK(hipMalloc(&data, bytes));
    CHECK(hipMalloc(&send, bytes));
    CHECK(hipMalloc(&out, bytes));
    // Pinned staging buffers, as MPI codes that stage through the host use.
    float2 *hsend = nullptr, *hrecv = nullptr;
    CHECK(hipHostMalloc(&hsend, bytes, hipHostMallocDefault));
    CHECK(hipHostMalloc(&hrecv, bytes, hipHostMallocDefault));
    std::vector<float2> ones(elems, make_float2(1.f, 0.f));

    FFTCHECK(rocfft_setup());
    rocfft_plan plan = nullptr;
    size_t len = n;
    FFTCHECK(rocfft_plan_create(&plan, rocfft_placement_inplace, rocfft_transform_type_complex_forward,
                                rocfft_precision_single, 1, &len, b, nullptr));
    size_t wbytes = 0;
    FFTCHECK(rocfft_plan_get_work_buffer_size(plan, &wbytes));
    void* work = nullptr;
    rocfft_execution_info info = nullptr;
    FFTCHECK(rocfft_execution_info_create(&info));
    if(wbytes)
    {
        CHECK(hipMalloc(&work, wbytes));
        FFTCHECK(rocfft_execution_info_set_work_buffer(info, work, wbytes));
    }

    const int threads = 256, blocks = (elems + threads - 1) / threads;
    std::vector<double> ms;
    for(int it = 0; it < iters + 2; ++it)
    {
        CHECK(hipMemcpy(data, ones.data(), bytes, hipMemcpyHostToDevice));
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        void* d = data;
        FFTCHECK(rocfft_execute(plan, &d, nullptr, info));
        hipLaunchKernelGGL(pack, dim3(blocks), dim3(threads), 0, 0, data, send, n, b);
        CHECK(hipGetLastError());
        CHECK(hipMemcpy(hsend, send, bytes, hipMemcpyDeviceToHost));
        MPI_Alltoall(hsend, 2 * b * b, MPI_FLOAT, hrecv, 2 * b * b, MPI_FLOAT, MPI_COMM_WORLD);
        CHECK(hipMemcpy(send, hrecv, bytes, hipMemcpyHostToDevice));
        hipLaunchKernelGGL(unpack, dim3(blocks), dim3(threads), 0, 0, send, out, n, b);
        CHECK(hipGetLastError());
        void* o = out;
        FFTCHECK(rocfft_execute(plan, &o, nullptr, info));
        CHECK(hipDeviceSynchronize());
        if(it >= 2) ms.push_back(1e3 * (MPI_Wtime() - t0));
    }
    std::sort(ms.begin(), ms.end());
    double mine = ms[ms.size() / 2];
    std::vector<double> all(P);
    MPI_Gather(&mine, 1, MPI_DOUBLE, all.data(), 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Check: origin == n*n, a sample of other outputs ~ 0 (relative to n*n).
    std::vector<float2> h(elems);
    CHECK(hipMemcpy(h.data(), out, bytes, hipMemcpyDeviceToHost));
    double big = double(n) * n, worst = 0;
    for(size_t k = 0; k < elems; k += 9973)
        if(!(rank == 0 && k == 0)) worst = std::max(worst, std::hypot(h[k].x, h[k].y) / big);
    int ok = worst < 1e-5;
    if(rank == 0) ok = ok && std::fabs(h[0].x - big) / big < 1e-4;
    int all_ok = 0;
    MPI_Reduce(&ok, &all_ok, 1, MPI_INT, MPI_MIN, 0, MPI_COMM_WORLD);
    if(rank == 0)
    {
        std::vector<double> s = all;
        std::sort(s.begin(), s.end());
        std::printf("FFT ranks=%d n=%d iters=%d ms_per_transform=%.3f skew_pct=%.2f check=%s\n", P, n, iters,
                    s[s.size() / 2], 100.0 * (s.back() - s.front()) / s.front(), all_ok ? "ok" : "bad");
        std::fflush(stdout);
    }
    CHECK(hipHostFree(hsend));
    CHECK(hipHostFree(hrecv));
    for(void* p : {(void*) data, (void*) send, (void*) out})
        CHECK(hipFree(p));
    if(work) CHECK(hipFree(work));
    FFTCHECK(rocfft_execution_info_destroy(info));
    FFTCHECK(rocfft_plan_destroy(plan));
    rocfft_cleanup();
    MPI_Finalize();
    return 0;
}

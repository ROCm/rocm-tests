// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Large dense solvers through rocSOLVER, the path of solver-heavy science codes (QMCPACK, CP2K).
//   solver_big <n_lu> <n_eig>
// LU factorization and solve of a random diagonally dominant n_lu x n_lu system (rocsolver_dgetrf_64, dgetrs_64: the
// 32-bit API faults for n_lu^2 above 2^31), then the
// relative residual ||Ax - b|| / ||b|| with rocblas_dgemv against a kept copy of A; then the symmetric eigensolver
// (rocsolver_dsyevd_64) on a random n_eig x n_eig matrix. Prints:
//   SOLVER n_lu=<n> getrf_s=<t> getrs_s=<t> resid=<r> n_eig=<m> syevd_s=<t> info=<getrf info,syevd info>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(x)                                                                                   \
    do {                                                                                           \
        auto e_ = (x);                                                                             \
        if(e_ != 0) { fprintf(stderr, "error %d at %s:%d\n", (int) e_, __FILE__, __LINE__); exit(1); } \
    } while(0)

__global__ void fill(double* a, size_t n, size_t ld, unsigned seed, bool sym, double diag)
{
    // grid-stride: an AQL dispatch holds at most 2^32 work-items, n*n is 10^10 at n = 100,000
    for(size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x; i < n * n; i += (size_t) gridDim.x * blockDim.x)
    {
        size_t r = i % n, c = i / n;
        size_t lo = sym ? (r < c ? r : c) : r, hi = sym ? (r < c ? c : r) : c;
        unsigned x = (unsigned) (lo * 2654435761u) ^ (unsigned) (hi * 40503u) ^ seed;
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        double v = (x & 0xffffff) / double(0x1000000) - 0.5;
        a[c * ld + r] = v + (r == c ? diag : 0.0);
    }
}

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv)
{
    size_t n = argc > 1 ? atol(argv[1]) : 40000, m = argc > 2 ? atol(argv[2]) : 8000;
    rocblas_handle h;
    CHECK(rocblas_create_handle(&h));
    double *A, *A0, *b, *x, *E, *w, *work;
    int64_t *ipiv, *info;
    CHECK(hipMalloc(&A, n * n * sizeof(double)));
    CHECK(hipMalloc(&A0, n * n * sizeof(double)));
    CHECK(hipMalloc(&b, n * sizeof(double)));
    CHECK(hipMalloc(&x, n * sizeof(double)));
    CHECK(hipMalloc(&ipiv, n * sizeof(int64_t)));
    CHECK(hipMalloc(&info, 2 * sizeof(int64_t)));
    fill<<<65536, 256>>>(A, n, n, 7u, false, (double) n * 0.5);
    CHECK(hipGetLastError());
    CHECK(hipMemcpy(A0, A, n * n * sizeof(double), hipMemcpyDeviceToDevice));
    std::vector<double> hb(n);
    for(size_t i = 0; i < n; ++i) hb[i] = std::sin(0.001 * i) + 1.0;
    CHECK(hipMemcpy(b, hb.data(), n * sizeof(double), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(x, b, n * sizeof(double), hipMemcpyDeviceToDevice));
    CHECK(hipDeviceSynchronize());
    double t0 = now();
    CHECK(rocsolver_dgetrf_64(h, n, n, A, n, ipiv, info));
    CHECK(hipDeviceSynchronize());
    double t1 = now();
    CHECK(rocsolver_dgetrs_64(h, rocblas_operation_none, n, 1, A, n, ipiv, x, n));
    CHECK(hipDeviceSynchronize());
    double t2 = now();
    double one = 1.0, mone = -1.0, rn = 0, bn = 0;
    CHECK(rocblas_dnrm2_64(h, n, b, 1, &bn));
    CHECK(rocblas_dgemv_64(h, rocblas_operation_none, n, n, &one, A0, n, x, 1, &mone, b, 1));
    CHECK(rocblas_dnrm2_64(h, n, b, 1, &rn));
    CHECK(hipFree(A));
    CHECK(hipFree(A0));
    CHECK(hipMalloc(&E, m * m * sizeof(double)));
    CHECK(hipMalloc(&w, m * sizeof(double)));
    CHECK(hipMalloc(&work, m * sizeof(double)));
    fill<<<65536, 256>>>(E, m, m, 11u, true, 0.0);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    double t3 = now();
    CHECK(rocsolver_dsyevd_64(h, rocblas_evect_original, rocblas_fill_lower, m, E, m, w, work, info + 1));
    CHECK(hipDeviceSynchronize());
    double t4 = now();
    int64_t hinfo[2];
    CHECK(hipMemcpy(hinfo, info, sizeof(hinfo), hipMemcpyDeviceToHost));
    printf("SOLVER n_lu=%zu getrf_s=%.2f getrs_s=%.3f resid=%.3e n_eig=%zu syevd_s=%.2f info=%ld,%ld\n", n, t1 - t0, t2 - t1,
           rn / bn, m, t4 - t3, (long) hinfo[0], (long) hinfo[1]);
    rocblas_destroy_handle(h);
    return 0;
}

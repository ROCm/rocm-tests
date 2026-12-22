// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

// Iterative-solver mini-apps: many short dependent kernels, and independent work on several streams.
//   hpc_solvers cg [iters]          conjugate gradient on the 2D Poisson matrix (5-point, 2048 x 2048),
//                                   7 kernels per iteration, deterministic two-stage dot products
//   hpc_solvers streams [kernels]   independent smoothing kernels (64 blocks each, ~0.3 ms) on 1 stream, then
//                                   round-robin on 4 streams; the ratio is the concurrency the GPU delivered
// Prints:
//   SOLVER app=cg iters=<n> iter_per_s=<rate> rel_residual=<|r|/|b| at the end>
//   SOLVER app=streams kernels=<n> one_stream_ms=<t1> four_streams_ms=<t4> concurrency=<t1/t4> checksum=<sum>
#include <hip/hip_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x)                                                                                    \
    do                                                                                              \
    {                                                                                               \
        hipError_t e_ = (x);                                                                        \
        if(e_ != hipSuccess)                                                                        \
        {                                                                                           \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); \
            std::exit(2);                                                                           \
        }                                                                                           \
    } while(0)

constexpr int BLK = 256;

// y = A x for the 5-point Laplacian with zero boundary, on an n x n grid.
__global__ void spmv(const double* x, double* y, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= n * n) return;
    int r = i / n, c = i % n;
    double v = 4.0 * x[i];
    if(c > 0) v -= x[i - 1];
    if(c < n - 1) v -= x[i + 1];
    if(r > 0) v -= x[i - n];
    if(r < n - 1) v -= x[i + n];
    y[i] = v;
}

// Per-block partial sums of a .* b (stage 1) and their sum in fixed order (stage 2).
__global__ void dot_partial(const double* a, const double* b, double* part, int len)
{
    __shared__ double s[BLK];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    s[threadIdx.x] = i < len ? a[i] * b[i] : 0.0;
    __syncthreads();
    for(int k = BLK / 2; k > 0; k >>= 1)
    {
        if(threadIdx.x < k) s[threadIdx.x] += s[threadIdx.x + k];
        __syncthreads();
    }
    if(threadIdx.x == 0) part[blockIdx.x] = s[0];
}

__global__ void dot_final(const double* part, int nparts, double* out)
{
    __shared__ double s[BLK];
    double v = 0.0;
    for(int i = threadIdx.x; i < nparts; i += BLK) v += part[i];
    s[threadIdx.x] = v;
    __syncthreads();
    for(int k = BLK / 2; k > 0; k >>= 1)
    {
        if(threadIdx.x < k) s[threadIdx.x] += s[threadIdx.x + k];
        __syncthreads();
    }
    if(threadIdx.x == 0) *out = s[0];
}

// x += alpha p; r -= alpha q, with alpha = rr / pq read on the device.
__global__ void update_xr(double* x, double* r, const double* p, const double* q, const double* rr, const double* pq, int len)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= len) return;
    double alpha = *rr / *pq;
    x[i] += alpha * p[i];
    r[i] -= alpha * q[i];
}

// p = r + beta p, with beta = rr_new / rr_old.
__global__ void update_p(double* p, const double* r, const double* rr_new, const double* rr_old, int len)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= len) return;
    p[i] = r[i] + (*rr_new / *rr_old) * p[i];
}

__global__ void smooth(float* tile, int iters)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = tile[i];
    for(int k = 0; k < iters; ++k) v = v * 0.999f + 0.001f;
    tile[i] = v;
}

static int run_cg(int iters)
{
    const int n = 2048, len = n * n, nb = (len + BLK - 1) / BLK;
    double *x, *r, *p, *q, *part, *sc;  // sc: rr_old, rr_new, pq
    CHECK(hipMalloc(&x, len * sizeof(double)));
    CHECK(hipMalloc(&r, len * sizeof(double)));
    CHECK(hipMalloc(&p, len * sizeof(double)));
    CHECK(hipMalloc(&q, len * sizeof(double)));
    CHECK(hipMalloc(&part, nb * sizeof(double)));
    CHECK(hipMalloc(&sc, 3 * sizeof(double)));
    std::vector<double> b(len, 1.0);
    CHECK(hipMemset(x, 0, len * sizeof(double)));
    CHECK(hipMemcpy(r, b.data(), len * sizeof(double), hipMemcpyHostToDevice));  // r = b - A*0
    CHECK(hipMemcpy(p, b.data(), len * sizeof(double), hipMemcpyHostToDevice));
    double *rr_old = sc, *rr_new = sc + 1, *pq = sc + 2;
    hipLaunchKernelGGL(dot_partial, dim3(nb), dim3(BLK), 0, 0, r, r, part, len);
    hipLaunchKernelGGL(dot_final, dim3(1), dim3(BLK), 0, 0, part, nb, rr_old);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    for(int it = 0; it < iters; ++it)
    {
        hipLaunchKernelGGL(spmv, dim3(nb), dim3(BLK), 0, 0, p, q, n);
        hipLaunchKernelGGL(dot_partial, dim3(nb), dim3(BLK), 0, 0, p, q, part, len);
        hipLaunchKernelGGL(dot_final, dim3(1), dim3(BLK), 0, 0, part, nb, pq);
        hipLaunchKernelGGL(update_xr, dim3(nb), dim3(BLK), 0, 0, x, r, p, q, rr_old, pq, len);
        hipLaunchKernelGGL(dot_partial, dim3(nb), dim3(BLK), 0, 0, r, r, part, len);
        hipLaunchKernelGGL(dot_final, dim3(1), dim3(BLK), 0, 0, part, nb, rr_new);
        hipLaunchKernelGGL(update_p, dim3(nb), dim3(BLK), 0, 0, p, r, rr_new, rr_old, len);
        std::swap(rr_old, rr_new);
    }
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double rr = 0;
    CHECK(hipMemcpy(&rr, rr_old, sizeof(double), hipMemcpyDeviceToHost));
    std::printf("SOLVER app=cg iters=%d iter_per_s=%.1f rel_residual=%.6e\n", iters, iters / s, std::sqrt(rr / len));
    for(double* b : {x, r, p, q, part, sc}) CHECK(hipFree(b));
    return 0;
}

static double time_kernels(const std::vector<hipStream_t>& st, float* buf, int kernels, int iters)
{
    CHECK(hipDeviceSynchronize());
    auto t0 = std::chrono::steady_clock::now();
    for(int k = 0; k < kernels; ++k)
        hipLaunchKernelGGL(smooth, dim3(64), dim3(BLK), 0, st[k % st.size()], buf + size_t(k % st.size()) * 64 * BLK, iters);
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

static int run_streams(int kernels)
{
    const int ns = 4, iters = 200000;
    std::vector<hipStream_t> st(ns);
    for(auto& s : st) CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    float* buf;
    CHECK(hipMalloc(&buf, size_t(ns) * 64 * BLK * sizeof(float)));
    CHECK(hipMemset(buf, 0, size_t(ns) * 64 * BLK * sizeof(float)));
    time_kernels({st[0]}, buf, 4, iters);  // warm-up
    double t1 = time_kernels({st[0]}, buf, kernels, iters);
    double t4 = time_kernels(st, buf, kernels, iters);
    std::vector<float> h(size_t(ns) * 64 * BLK);
    CHECK(hipMemcpy(h.data(), buf, h.size() * sizeof(float), hipMemcpyDeviceToHost));
    double sum = 0;
    for(float v : h) sum += v;
    std::printf("SOLVER app=streams kernels=%d one_stream_ms=%.3f four_streams_ms=%.3f concurrency=%.2f checksum=%.6g\n",
                kernels, t1, t4, t1 / t4, sum);
    for(auto& s : st) CHECK(hipStreamDestroy(s));
    CHECK(hipFree(buf));
    return 0;
}

int main(int argc, char** argv)
{
    const char* app = argc > 1 ? argv[1] : "cg";
    int n = argc > 2 ? std::atoi(argv[2]) : 0;
    if(std::strcmp(app, "cg") == 0) return run_cg(n ? n : 300);
    return run_streams(n ? n : 64);
}

/*
Copyright (c) 2025 Advanced Micro Devices, Inc. All rights reserved.
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <hip/hip_cooperative_groups.h>
#include <hip/hip_runtime.h>
#include <iostream>
#include <vector>

#include <rocblas/rocblas.h>
#include <rocsolver/rocsolver.h>

namespace cg = cooperative_groups;

constexpr int HEAVY_THREAD_RATIO = 200;
constexpr int MEDIUM_THREAD_RATIO = 10;
constexpr int HEAVY_ITERATIONS = 20000;
constexpr int MEDIUM_ITERATIONS = 100;

// Phase-2 overlap tuning. phase2_iters is auto-calibrated on the host so the
// light-thread Phase-2 work fills TARGET_IMPROVEMENT of the straggler gap on
// any GPU; PHASE2_PROBE_ITERS is only the calibration probe size.
constexpr double TARGET_IMPROVEMENT = 0.06; // mid of the 4-8% band
constexpr int PHASE2_PROBE_ITERS = 4000;

#define HIP_CHECK(cmd)                                                         \
  {                                                                            \
    hipError_t error = cmd;                                                    \
    if (error != hipSuccess) {                                                 \
      std::cerr << "HIP error: " << hipGetErrorString(error) << " at "         \
                << __FILE__ << ":" << __LINE__ << std::endl;                   \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  }

#define ROCBLAS_CHECK(cmd)                                                     \
  {                                                                            \
    rocblas_status status = cmd;                                               \
    if (status != rocblas_status_success) {                                    \
      std::cerr << "rocBLAS error at " << __FILE__ << ":" << __LINE__          \
                << std::endl;                                                  \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  }

#define ROCSOLVER_CHECK(cmd)                                                   \
  {                                                                            \
    rocblas_status status = cmd;                                               \
    if (status != rocblas_status_success) {                                    \
      std::cerr << "rocSOLVER error at " << __FILE__ << ":" << __LINE__        \
                << std::endl;                                                  \
      exit(EXIT_FAILURE);                                                      \
    }                                                                          \
  }

// ----------------------------------------------------------------------------
// Split barrier kernel: barrier_arrive() lets light threads do independent
// Phase-2 work while heavy threads finish Phase 1.
//
// CHANGE 3 (DCE fix): every thread writes its Phase-2 result to d_scratch[gid].
// Without this, local_computation is only read for gid==0 and -O3 deletes all
// three Phase-2 loops for the other threads, so there is nothing to overlap.
// ----------------------------------------------------------------------------
static __global__ void unbalanced_matrix_init_kernel_split(double *matrix,
                                                           int *flag,
                                                           double *scratch,
                                                           int N,
                                                           int phase2_iters) {
  cg::grid_group grid = cg::this_grid();

  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  int total_threads = gridDim.x * blockDim.x;

  for (int i = gid; i < N * N; i += total_threads) {
    int row = i / N;
    int col = i % N;

    if (gid < total_threads / HEAVY_THREAD_RATIO) {
      double sum = 0.0;
      for (int k = 0; k < HEAVY_ITERATIONS; k++) {
        sum += sin((double)(row + k) * 0.01) * cos((double)(col + k) * 0.01);
      }
      matrix[i] = sum / (double)HEAVY_ITERATIONS;
      if (row == col)
        matrix[i] += N;
    } else if (gid < total_threads / MEDIUM_THREAD_RATIO) {
      double sum = 0.0;
      for (int k = 0; k < MEDIUM_ITERATIONS; k++) {
        sum += sin((double)(row + k) * 0.1) * cos((double)(col + k) * 0.1);
      }
      matrix[i] = sum / (double)MEDIUM_ITERATIONS;
      if (row == col)
        matrix[i] += N;
    } else {
      matrix[i] =
          (row == col) ? (double)N + 1.0 : (double)((row + col) % 3) - 1.0;
    }
  }

  auto tok = grid.barrier_arrive();

  // Only the early-finishing (light) threads run the independent Phase-2 work,
  // so it overlaps the heavy stragglers still completing Phase 1. The work is
  // independent of `matrix`, so it is legal to hoist before the wait.
  const int phase2_start = total_threads / MEDIUM_THREAD_RATIO;
  if (gid >= phase2_start) {
    double local_computation = 0.0;
    for (int iter = 0; iter < phase2_iters; iter++) {
      local_computation +=
          sin((double)gid * 0.01 + iter) * cos((double)gid * 0.02 + iter);
    }
    scratch[gid] = local_computation; // keep Phase-2 work live (defeats DCE)
  }

  grid.barrier_wait(std::move(tok));

  if (gid == 0)
    *flag = 1;
}

// ----------------------------------------------------------------------------
// Traditional grid.sync() kernel: all threads wait idle at the barrier.
// Same DCE fix applied so both kernels do identical observable work.
// ----------------------------------------------------------------------------
static __global__ void unbalanced_matrix_init_kernel_old(double *matrix,
                                                         int *flag,
                                                         double *scratch,
                                                         int N,
                                                         int phase2_iters) {
  cg::grid_group grid = cg::this_grid();

  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  int total_threads = gridDim.x * blockDim.x;

  for (int i = gid; i < N * N; i += total_threads) {
    int row = i / N;
    int col = i % N;

    if (gid < total_threads / HEAVY_THREAD_RATIO) {
      double sum = 0.0;
      for (int k = 0; k < HEAVY_ITERATIONS; k++) {
        sum += sin((double)(row + k) * 0.01) * cos((double)(col + k) * 0.01);
      }
      matrix[i] = sum / (double)HEAVY_ITERATIONS;
      if (row == col)
        matrix[i] += N;
    } else if (gid < total_threads / MEDIUM_THREAD_RATIO) {
      double sum = 0.0;
      for (int k = 0; k < MEDIUM_ITERATIONS; k++) {
        sum += sin((double)(row + k) * 0.1) * cos((double)(col + k) * 0.1);
      }
      matrix[i] = sum / (double)MEDIUM_ITERATIONS;
      if (row == col)
        matrix[i] += N;
    } else {
      matrix[i] =
          (row == col) ? (double)N + 1.0 : (double)((row + col) % 3) - 1.0;
    }
  }

  grid.sync();

  // Identical Phase-2 work to the split kernel, but here it can only start
  // AFTER every thread has cleared grid.sync() (light threads sat idle during
  // the heavy Phase 1), so it is serialized behind the straggler gap.
  const int phase2_start = total_threads / MEDIUM_THREAD_RATIO;
  if (gid >= phase2_start) {
    double local_computation = 0.0;
    for (int iter = 0; iter < phase2_iters; iter++) {
      local_computation +=
          sin((double)gid * 0.01 + iter) * cos((double)gid * 0.02 + iter);
    }
    scratch[gid] = local_computation;
  }

  if (gid == 0)
    *flag = 1;
}

static __global__ void nested_matrix_prep_kernel(double *matrix, int iter_num,
                                                 int N) {
  auto block = cg::this_thread_block();
  auto grid = cg::this_grid();

  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  int total_threads = gridDim.x * blockDim.x;

  auto grid_tok = grid.barrier_arrive();

  for (int i = gid; i < N * N; i += total_threads) {
    int row = i / N;
    int col = i % N;

    if (row == col) {
      matrix[i] = (double)N + (double)(iter_num + 1);
    } else {
      matrix[i] = sin((double)(row + col + iter_num) * 0.1);
    }
  }

  grid.barrier_wait(std::move(grid_tok));

  __shared__ double shared_sum;
  if (threadIdx.x == 0) {
    shared_sum = 0.0;
  }

  auto block_tok = block.barrier_arrive();

  if (gid < N * N) {
    atomicAdd(&shared_sum, matrix[gid] * 0.001);
  }

  block.barrier_wait(std::move(block_tok));
}

// ----------------------------------------------------------------------------
// Statistics helpers (change 4: median + coefficient of variation).
// ----------------------------------------------------------------------------
static double vec_mean(const std::vector<double> &v) {
  double s = 0.0;
  for (double x : v)
    s += x;
  return v.empty() ? 0.0 : s / (double)v.size();
}

static double vec_stddev(const std::vector<double> &v, double m) {
  if (v.empty())
    return 0.0;
  double s = 0.0;
  for (double x : v)
    s += (x - m) * (x - m);
  return std::sqrt(s / (double)v.size());
}

static double vec_median(std::vector<double> v) {
  if (v.empty())
    return 0.0;
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

/**
 * Compares split barrier (barrier_arrive/barrier_wait) vs traditional
 * grid.sync() KERNEL time under an unbalanced workload.
 *
 * Methodology:
 *   1 - Compare kernel time only; LU is reported separately (correctness).
 *   2 - Time on the GPU with hipEvent, not host chrono.
 *   1(paired) - split and old are timed back-to-back each run; the per-run
 *       ratio cancels shared clock/thermal transients.
 *   4 - Verdict uses the median ratio and reports coefficient of variation.
 *   5 - Warmup runs discarded; result gated on a noise tolerance + CV.
 */
bool unbalanced_workload_with_rocsolver(int N = 1024, int num_runs = 100) {
  const int threads = 1024;
  const int blocks = 64;
  const int total_threads = threads * blocks;

  const int warmup = 5;                 // discard first runs (DVFS ramp, caches)
  const double CV_THRESHOLD = 3.0;      // % — above this the result is unreliable
  const double RATIO_TOLERANCE = 1.02;  // split may be <=2% slower and still pass

  // CHANGE 5: enough runs for stable stats (also removes the num_runs==1 UB).
  if (num_runs < warmup + 5) {
    std::cerr << "Error: need at least " << (warmup + 5)
              << " runs for stable statistics (got " << num_runs << ")"
              << std::endl;
    return false;
  }

  int device;
  hipDeviceProp_t device_properties;
  HIP_CHECK(hipGetDevice(&device));
  HIP_CHECK(hipGetDeviceProperties(&device_properties, device));
  if (!device_properties.cooperativeLaunch) {
    std::cerr << "Device doesn't support cooperative launch!" << std::endl;
    return false;
  }

  double *d_matrix, *d_scratch;
  int *d_ipiv, *d_info, *d_flag;
  HIP_CHECK(hipMalloc(&d_matrix, N * N * sizeof(double)));
  HIP_CHECK(hipMalloc(&d_scratch, total_threads * sizeof(double))); // CHANGE 3
  HIP_CHECK(hipMalloc(&d_ipiv, N * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_info, sizeof(int)));
  HIP_CHECK(hipMalloc(&d_flag, sizeof(int)));

  rocblas_handle handle;
  ROCBLAS_CHECK(rocblas_create_handle(&handle));

  int h_phase2_iters = PHASE2_PROBE_ITERS; // set by auto-calibration below
  void *args[] = {&d_matrix, &d_flag, &d_scratch, (void *)&N, &h_phase2_iters};
  dim3 grid(blocks);
  dim3 block(threads);

  // CHANGE 2: hipEvent GPU timer, returns milliseconds.
  hipEvent_t ev_start, ev_stop;
  HIP_CHECK(hipEventCreate(&ev_start));
  HIP_CHECK(hipEventCreate(&ev_stop));

  auto time_kernel = [&](void *kernel) -> double {
    HIP_CHECK(hipMemset(d_flag, 0, sizeof(int)));
    HIP_CHECK(hipEventRecord(ev_start, 0));
    HIP_CHECK(hipLaunchCooperativeKernel(kernel, grid, block, args, 0, 0));
    HIP_CHECK(hipEventRecord(ev_stop, 0));
    HIP_CHECK(hipEventSynchronize(ev_stop));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, ev_start, ev_stop));
    return (double)ms;
  };

  auto time_lu = [&]() -> double {
    HIP_CHECK(hipEventRecord(ev_start, 0));
    ROCSOLVER_CHECK(rocsolver_dgetrf(handle, N, N, d_matrix, N, d_ipiv, d_info));
    HIP_CHECK(hipEventRecord(ev_stop, 0));
    HIP_CHECK(hipEventSynchronize(ev_stop));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, ev_start, ev_stop));
    return (double)ms;
  };

  // --- Auto-calibrate Phase-2 work so the overlap is ~TARGET on THIS GPU. ---
  // T_H  : Phase-1 + barrier wall time (phase2_iters = 0)
  // per-iter cost of the light Phase-2 loop at full occupancy, derived from a
  // probe run; iters chosen so Phase-2 wall = T_H * TARGET/(1-TARGET).
  auto median_of = [&](void *kernel, int reps) -> double {
    std::vector<double> v;
    for (int i = 0; i < reps; i++)
      v.push_back(time_kernel(kernel));
    return vec_median(v);
  };

  void *old_kernel = (void *)unbalanced_matrix_init_kernel_old;
  h_phase2_iters = 0;
  time_kernel(old_kernel); // warm
  double t_h = median_of(old_kernel, 7);

  h_phase2_iters = PHASE2_PROBE_ITERS;
  time_kernel(old_kernel); // warm
  double t_probe = median_of(old_kernel, 7);

  double per_iter = (t_probe - t_h) / (double)PHASE2_PROBE_ITERS;
  double l_target = t_h * (TARGET_IMPROVEMENT / (1.0 - TARGET_IMPROVEMENT));
  h_phase2_iters = (per_iter > 0.0) ? (int)std::llround(l_target / per_iter)
                                    : PHASE2_PROBE_ITERS;
  if (h_phase2_iters < 1)
    h_phase2_iters = 1;

  std::cout << "Auto-calibration: T_H=" << t_h << " ms, per-iter=" << per_iter
            << " ms, phase2_iters=" << h_phase2_iters << " (target overlap "
            << (TARGET_IMPROVEMENT * 100.0) << "%)" << std::endl;

  std::cout << "Paired kernel-time comparison (hipEvent, split vs grid.sync)"
            << std::endl;
  std::cout << "Grid: " << blocks << " blocks x " << threads
            << " threads, matrix " << N << "x" << N << std::endl;
  std::cout << "----------------------------------------" << std::endl;

  // CHANGE 2 warm-up: first rocSOLVER call does lazy workspace alloc/init
  // (multi-ms) — burn it before timing so it doesn't pollute the samples.
  time_kernel((void *)unbalanced_matrix_init_kernel_split);
  (void)time_lu();

  // CHANGE 3 verify correctness ONCE, outside the timed loop, for both kernels.
  {
    time_kernel((void *)unbalanced_matrix_init_kernel_split);
    int flag = 0;
    HIP_CHECK(hipMemcpy(&flag, d_flag, sizeof(int), hipMemcpyDeviceToHost));
    if (flag != 1) {
      std::cerr << "Error: split barrier flag verification failed" << std::endl;
      exit(EXIT_FAILURE);
    }

    time_kernel((void *)unbalanced_matrix_init_kernel_old);
    HIP_CHECK(hipMemcpy(&flag, d_flag, sizeof(int), hipMemcpyDeviceToHost));
    if (flag != 1) {
      std::cerr << "Error: old API flag verification failed" << std::endl;
      exit(EXIT_FAILURE);
    }

    double lu_ms = time_lu();
    int h_info = 0;
    HIP_CHECK(hipMemcpy(&h_info, d_info, sizeof(int), hipMemcpyDeviceToHost));
    if (h_info != 0) {
      std::cerr << "Error: LU factorization failed (info=" << h_info << ")"
                << std::endl;
      exit(EXIT_FAILURE);
    }
    std::cout << "LU factorization time (reported, not part of verdict): "
              << lu_ms << " ms" << std::endl;
  }

  // CHANGE 1 (paired): time split & old back-to-back each run; record ratio.
  std::vector<double> split_times, old_times, ratios;

  for (int run = 0; run < num_runs; run++) {
    double t_split = time_kernel((void *)unbalanced_matrix_init_kernel_split);
    double t_old = time_kernel((void *)unbalanced_matrix_init_kernel_old);

    if (run >= warmup) {
      split_times.push_back(t_split);
      old_times.push_back(t_old);
      ratios.push_back(t_split / t_old);
    }

    std::cout << "  Run " << (run + 1) << ": split=" << t_split
              << " ms, old=" << t_old << " ms, ratio=" << (t_split / t_old)
              << (run < warmup ? "  (warmup, skipped)" : "") << std::endl;
  }

  // CHANGE 4: median + coefficient of variation.
  double split_mean = vec_mean(split_times);
  double old_mean = vec_mean(old_times);
  double split_cv = vec_stddev(split_times, split_mean) / split_mean * 100.0;
  double old_cv = vec_stddev(old_times, old_mean) / old_mean * 100.0;

  double ratio_mean = vec_mean(ratios);
  double ratio_med = vec_median(ratios);
  double ratio_cv = vec_stddev(ratios, ratio_mean) / ratio_mean * 100.0;

  std::cout << "========================================" << std::endl;
  std::cout << "PERFORMANCE COMPARISON (kernel time only)" << std::endl;
  std::cout << "========================================" << std::endl;
  std::cout << "Samples (post-warmup): " << ratios.size() << std::endl;
  std::cout << "Split : mean=" << split_mean << " ms, median="
            << vec_median(split_times) << " ms, CV=" << split_cv << "%"
            << std::endl;
  std::cout << "Old   : mean=" << old_mean << " ms, median="
            << vec_median(old_times) << " ms, CV=" << old_cv << "%" << std::endl;
  std::cout << "Ratio (split/old): mean=" << ratio_mean
            << ", median=" << ratio_med << ", CV=" << ratio_cv << "%"
            << std::endl;
  std::cout << "----------------------------------------" << std::endl;

  // CHANGE 5: gate on measured noise, then on a tolerance.
  bool reliable = (split_cv <= CV_THRESHOLD) && (old_cv <= CV_THRESHOLD);
  if (!reliable) {
    std::cout << "WARNING: high variance (CV exceeds " << CV_THRESHOLD
              << "%). Lock GPU clocks (rocm-smi --setperflevel high), "
                 "isolate the device (HIP_VISIBLE_DEVICES), and rerun."
              << std::endl;
  }

  double pct = (ratio_med - 1.0) * 100.0; // negative => split faster
  if (ratio_med < 1.0) {
    std::cout << "Split barrier is faster by " << std::abs(pct)
              << "% (median ratio)" << std::endl;
  } else {
    std::cout << "Split barrier is slower by " << std::abs(pct)
              << "% (median ratio)" << std::endl;
  }

  bool test_passed = reliable && (ratio_med <= RATIO_TOLERANCE);

  std::cout << "========================================" << std::endl;
  if (!reliable) {
    std::cout << "INCONCLUSIVE: variance too high to judge performance"
              << std::endl;
  } else if (test_passed) {
    std::cout << "PASSED: split barrier is equivalent or faster" << std::endl;
  } else {
    std::cout << "FAILED: split barrier is measurably slower" << std::endl;
  }
  std::cout << "========================================" << std::endl;

  HIP_CHECK(hipEventDestroy(ev_start));
  HIP_CHECK(hipEventDestroy(ev_stop));
  HIP_CHECK(hipFree(d_matrix));
  HIP_CHECK(hipFree(d_scratch));
  HIP_CHECK(hipFree(d_ipiv));
  HIP_CHECK(hipFree(d_info));
  HIP_CHECK(hipFree(d_flag));
  ROCBLAS_CHECK(rocblas_destroy_handle(handle));

  return test_passed;
}

/**
 * Tests nested barriers (grid + block level) with multiple rocSOLVER
 * operations. (Correctness / stress; not a perf verdict.)
 */
void multiple_nested_iterations_with_rocsolver(int N = 512,
                                               int iterations = 100) {
  const int threads = 256;
  const int blocks = 16;

  int device;
  hipDeviceProp_t device_properties;
  HIP_CHECK(hipGetDevice(&device));
  HIP_CHECK(hipGetDeviceProperties(&device_properties, device));
  if (!device_properties.cooperativeLaunch) {
    std::cerr << "Device doesn't support cooperative launch!" << std::endl;
    return;
  }

  double *d_matrix, *d_tau;
  int *d_ipiv, *d_info;
  HIP_CHECK(hipMalloc(&d_matrix, N * N * sizeof(double)));
  HIP_CHECK(hipMalloc(&d_ipiv, N * sizeof(int)));
  HIP_CHECK(hipMalloc(&d_info, sizeof(int)));
  HIP_CHECK(hipMalloc(&d_tau, N * sizeof(double)));

  rocblas_handle handle;
  ROCBLAS_CHECK(rocblas_create_handle(&handle));

  hipEvent_t ev_start, ev_stop;
  HIP_CHECK(hipEventCreate(&ev_start));
  HIP_CHECK(hipEventCreate(&ev_stop));

  int iter_num = 0;
  void *args[] = {&d_matrix, &iter_num, (void *)&N};
  dim3 grid(blocks);
  dim3 block(threads);

  std::cout << "Testing multiple nested barriers with matrix operations"
            << std::endl;
  std::cout << "Grid size: " << blocks << " blocks x " << threads << " threads"
            << std::endl;
  std::cout << "Matrix size: " << N << "x" << N << std::endl;
  std::cout << "Iterations: " << iterations << std::endl;

  std::vector<double> kernel_times, lu_times, qr_times, cholesky_times;

  // Warm up rocSOLVER once so the first factorization's lazy init is excluded.
  ROCSOLVER_CHECK(rocsolver_dgetrf(handle, N, N, d_matrix, N, d_ipiv, d_info));
  HIP_CHECK(hipDeviceSynchronize());

  auto time_op = [&](auto fn) -> double {
    HIP_CHECK(hipEventRecord(ev_start, 0));
    fn();
    HIP_CHECK(hipEventRecord(ev_stop, 0));
    HIP_CHECK(hipEventSynchronize(ev_stop));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, ev_start, ev_stop));
    return (double)ms;
  };

  std::cout << "\nProgress:" << std::endl;

  for (int iter = 0; iter < iterations; iter++) {
    iter_num = iter;

    double kernel_ms = time_op([&]() {
      HIP_CHECK(hipLaunchCooperativeKernel((void *)nested_matrix_prep_kernel,
                                           grid, block, args, 0, 0));
    });
    if (iter > 0) // skip warmup run (change 4/5 consistency with test 1)
      kernel_times.push_back(kernel_ms);

    if (iter % 3 == 0) {
      double op_ms = time_op([&]() {
        ROCSOLVER_CHECK(
            rocsolver_dgetrf(handle, N, N, d_matrix, N, d_ipiv, d_info));
      });
      lu_times.push_back(op_ms);
      int h_info;
      HIP_CHECK(hipMemcpy(&h_info, d_info, sizeof(int), hipMemcpyDeviceToHost));
      if (h_info != 0) {
        std::cerr << "Error: LU failed at iteration " << iter
                  << " with info = " << h_info << std::endl;
        exit(EXIT_FAILURE);
      }
      std::cout << "  Iter " << (iter + 1) << "/" << iterations
                << " [LU]: kernel=" << kernel_ms << " ms, LU=" << op_ms
                << " ms" << std::endl;

    } else if (iter % 3 == 1) {
      double op_ms = time_op([&]() {
        ROCSOLVER_CHECK(rocsolver_dgeqrf(handle, N, N, d_matrix, N, d_tau));
      });
      qr_times.push_back(op_ms);
      std::cout << "  Iter " << (iter + 1) << "/" << iterations
                << " [QR]: kernel=" << kernel_ms << " ms, QR=" << op_ms
                << " ms" << std::endl;

    } else {
      // Make matrix symmetric positive definite for Cholesky.
      std::vector<double> h_matrix(N * N);
      HIP_CHECK(hipMemcpy(h_matrix.data(), d_matrix, N * N * sizeof(double),
                          hipMemcpyDeviceToHost));
      for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
          h_matrix[i * N + j] =
              (i == j) ? (double)(N + 10) : h_matrix[i * N + j] * 0.5478;
        }
      }
      HIP_CHECK(hipMemcpy(d_matrix, h_matrix.data(), N * N * sizeof(double),
                          hipMemcpyHostToDevice));

      double op_ms = time_op([&]() {
        ROCSOLVER_CHECK(rocsolver_dpotrf(handle, rocblas_fill_lower, N, d_matrix,
                                         N, d_info));
      });
      cholesky_times.push_back(op_ms);
      int h_info;
      HIP_CHECK(hipMemcpy(&h_info, d_info, sizeof(int), hipMemcpyDeviceToHost));
      if (h_info != 0) {
        std::cerr << "Error: Cholesky failed at iteration " << iter
                  << " with info = " << h_info << std::endl;
        exit(EXIT_FAILURE);
      }
      std::cout << "  Iter " << (iter + 1) << "/" << iterations
                << " [Cholesky]: kernel=" << kernel_ms << " ms, Cholesky="
                << op_ms << " ms" << std::endl;
    }
  }

  std::cout << "\n============================================" << std::endl;
  std::cout << "NESTED BARRIERS TEST SUMMARY" << std::endl;
  std::cout << "============================================" << std::endl;
  std::cout << "Total iterations completed: " << iterations << std::endl;
  std::cout << "\nAverage Timings:" << std::endl;
  std::cout << "  Kernel (nested barriers): " << vec_mean(kernel_times)
            << " ms (median " << vec_median(kernel_times) << ")" << std::endl;
  std::cout << "  LU factorization:         " << vec_mean(lu_times) << " ms ("
            << lu_times.size() << " runs)" << std::endl;
  std::cout << "  QR factorization:         " << vec_mean(qr_times) << " ms ("
            << qr_times.size() << " runs)" << std::endl;
  std::cout << "  Cholesky factorization:   " << vec_mean(cholesky_times)
            << " ms (" << cholesky_times.size() << " runs)" << std::endl;
  std::cout << "============================================" << std::endl;

  HIP_CHECK(hipEventDestroy(ev_start));
  HIP_CHECK(hipEventDestroy(ev_stop));
  HIP_CHECK(hipFree(d_matrix));
  HIP_CHECK(hipFree(d_ipiv));
  HIP_CHECK(hipFree(d_info));
  HIP_CHECK(hipFree(d_tau));
  ROCBLAS_CHECK(rocblas_destroy_handle(handle));
}

int main(int argc, char **argv) {
  int matrix_size_test1 = 1024;
  int iterations_test1 = 100;
  int matrix_size_test2 = 512;
  int iterations_test2 = 100;

  if (argc > 1) {
    matrix_size_test1 = std::atoi(argv[1]);
    if (matrix_size_test1 <= 0) {
      std::cerr << "Error: Matrix size must be positive" << std::endl;
      return EXIT_FAILURE;
    }
  }
  if (argc > 2) {
    iterations_test1 = std::atoi(argv[2]);
    if (iterations_test1 <= 0) {
      std::cerr << "Error: Number of iterations must be positive" << std::endl;
      return EXIT_FAILURE;
    }
  }
  if (argc > 3) {
    matrix_size_test2 = std::atoi(argv[3]);
    if (matrix_size_test2 <= 0) {
      std::cerr << "Error: Matrix size for test 2 must be positive" << std::endl;
      return EXIT_FAILURE;
    }
  }
  if (argc > 4) {
    iterations_test2 = std::atoi(argv[4]);
    if (iterations_test2 <= 0) {
      std::cerr << "Error: Number of iterations for test 2 must be positive"
                << std::endl;
      return EXIT_FAILURE;
    }
  }
  if (argc > 5) {
    std::cerr << "Usage: " << argv[0]
              << " [matrix_size_test1] [iterations_test1] [matrix_size_test2] "
                 "[iterations_test2]"
              << std::endl;
    return EXIT_FAILURE;
  }

  std::cout << "========================================" << std::endl;
  std::cout << "CONFIGURATION" << std::endl;
  std::cout << "========================================" << std::endl;
  std::cout << "Test 1 (Unbalanced Workload):" << std::endl;
  std::cout << "  Matrix size: " << matrix_size_test1 << " x "
            << matrix_size_test1 << std::endl;
  std::cout << "  Runs:        " << iterations_test1 << std::endl;
  std::cout << "Test 2 (Nested Iterations):" << std::endl;
  std::cout << "  Matrix size: " << matrix_size_test2 << " x "
            << matrix_size_test2 << std::endl;
  std::cout << "  Iterations:  " << iterations_test2 << std::endl;
  std::cout << "========================================" << std::endl;
  std::cout << "NOTE: for low-noise results, run:" << std::endl;
  std::cout << "  rocm-smi --setperflevel high   # lock GPU clocks" << std::endl;
  std::cout << "  export HIP_VISIBLE_DEVICES=0   # isolate one idle GPU"
            << std::endl;
  std::cout << "========================================" << std::endl
            << std::endl;

  bool all_tests_passed = true;

  std::cout << "Unbalanced Workload" << std::endl;
  std::cout << "========================================" << std::endl;
  bool test1_passed =
      unbalanced_workload_with_rocsolver(matrix_size_test1, iterations_test1);
  all_tests_passed &= test1_passed;
  std::cout << std::endl;

  std::cout << "Multiple Nested Iterations" << std::endl;
  std::cout << "========================================" << std::endl;
  multiple_nested_iterations_with_rocsolver(matrix_size_test2,
                                            iterations_test2);
  std::cout << std::endl;

  std::cout << "========================================" << std::endl;
  if (all_tests_passed) {
    std::cout << "ALL SAMPLES COMPLETED SUCCESSFULLY!" << std::endl;
  } else {
    std::cout << "SAMPLES DID NOT PASS (see verdict above)" << std::endl;
  }
  std::cout << "========================================" << std::endl;

  return all_tests_passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

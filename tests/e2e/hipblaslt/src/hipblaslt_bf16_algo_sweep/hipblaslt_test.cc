/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include <fstream>
#include <iostream>
#include <optional>
#include <random>
#include <string>

#include "common/common_utils.hpp"
#include "common/hipblaslt_gemm.hpp"

template <typename T>
using Xvec = HVector<T>;

int main(int argc, char *argv[]) try {
  size_t m = 262144, n = 131072, k = 1024, batch_size = 1;
  float alpha{1.0}, beta{1}, Xascale{1}, Xbscale{1};

  using TypeA = hip_bfloat16;
  using TypeB = hip_bfloat16;
  using TypeC = hip_bfloat16;
  using TypeD = hip_bfloat16;

  // A, B, C, D, the two scale vectors, and the 76 MiB workspace. 128 GiB
  // devices and partitions cannot hold this working set.
  const size_t required_bytes =
      (m * k + n * k) * batch_size * sizeof(TypeA) +
      (m * n) * batch_size * sizeof(TypeC) * 2 +
      8 * sizeof(float) +
      static_cast<size_t>(76) * 1024 * 1024;
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  CHK(hipMemGetInfo(&free_bytes, &total_bytes));
  if (free_bytes < required_bytes || total_bytes < required_bytes) {
    VLOG(0) << "SKIP_VRAM: need " << required_bytes
            << " bytes before runtime overhead, free " << free_bytes
            << " total " << total_bytes;
    return 0;
  }

  Xvec<TypeA> a(m * k * batch_size);
  Xvec<TypeB> b(n * k * batch_size);
  Xvec<TypeC> c(m * n * batch_size);
  Xvec<TypeD> d(m * n * batch_size, false);
  Xvec<float> ascale(4), bscale(4);

  initRange(a.data(), 0.01, 0.002, m * k);
  initRange(b.data(), 0.0, 0.0, n * k);

  initRange(ascale.data(), Xascale, 0.0, 4);
  initRange(bscale.data(), Xbscale, 0.0, 4);

  a.copyHToD();
  b.copyHToD();
  c.copyHToD();

  BlasLtGemm gemm;
  BlasLtGemm::Config cfg;

  cfg = BlasLtGemm::Config{
      .trans_a = HIPBLAS_OP_T,
      .trans_b = HIPBLAS_OP_N,
      .compute_type = HIPBLAS_COMPUTE_32F,
      .orderA = HIPBLASLT_ORDER_COL,
      .orderB = HIPBLASLT_ORDER_COL,
      .orderCD = HIPBLASLT_ORDER_COL,
      .m = m,
      .n = n,
      .k = k,
      .batch_size = batch_size,
      .epilogue = HIPBLASLT_EPILOGUE_DEFAULT,
      .max_algorithms = 128,
      .max_workspace_size = 76 * 1024 * 1024,
      .use_ascale = false,
      .use_bscale = false,
      .stream = 0,
  };

  VLOG(0) << "Running algorithm default";
  auto plan = gemm.createPlan(a.devPtr, b.devPtr, c.devPtr, static_cast<const TypeD*>(nullptr), d.devPtr,
                              alpha, beta, cfg);

  auto algos = gemm.getAlgorithms(plan, cfg, static_cast<const TypeD*>(nullptr));
  VLOG(0) << "total algos found " << algos.size();
  if (algos.empty()) {
    VLOG(0) << "FAIL: No valid algorithms returned by hipBLASLt";
    return 1;
  }

  size_t successful_algorithms = 0;
  for (size_t ii = 0; ii < algos.size(); ii++) {
    VLOG(0) << "algo: " << ii;

    gemm.run(a.devPtr, b.devPtr, c.devPtr, static_cast<const TypeD*>(nullptr), d.devPtr, alpha, beta,
             ascale.devPtr, bscale.devPtr, cfg, plan, algos[ii]);
    CHK(hipStreamSynchronize(cfg.stream));
    successful_algorithms++;

  } // for ii
  VLOG(0) << "PASS: Successfully ran " << successful_algorithms
          << " / " << algos.size() << " algorithms.";

  return 0;
} catch (std::exception &ex) {
  VLOG(0) << "Exception: " << ex.what();
  return 1;
} catch (...) {
  VLOG(0) << "Unknown exception";
  return 1;
}

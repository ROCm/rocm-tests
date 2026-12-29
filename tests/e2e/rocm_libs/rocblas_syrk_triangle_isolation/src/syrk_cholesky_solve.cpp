// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
syrk_cholesky_solve.cpp -- SYRK, Cholesky, and triangular solve as one device pipeline.

Builds the normal matrix A = G * G^T with a k=600 SYRK, solves A * x = b with
rocSOLVER, and compares x with the known solution.
*/

#include "syrk_common.h"

#include <cmath>
#include <rocsolver/rocsolver.h>

int main() {
    const char* name = "syrk_cholesky_solve";
    log_test_start(name, "Solve A*x=b with A built by a k=600 SYRK");

    const int n = 100;
    const int k = 600;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const double tolerance = 1e-3;
    const Handle handle;

    const std::vector<float> g = random_matrix(static_cast<size_t>(n) * k, 9999);
    const std::vector<float> x_expected = random_matrix(n, 111);
    const Reference ref = syrk_reference(rocblas_operation_none, n, k, g.data(), n);
    std::vector<float> b(n);
    for (int i = 0; i < n; i++) {
        double sum = 0.0;
        for (int j = 0; j < n; j++) sum += ref.value[i + static_cast<size_t>(j) * n] * x_expected[j];
        b[i] = static_cast<float>(sum);
    }

    const DeviceBuffer<float> d_g(g);
    const DeviceBuffer<float> d_a(canary_matrix(static_cast<size_t>(n) * n));
    const DeviceBuffer<float> d_x(b);
    const DeviceBuffer<rocblas_int> d_info(std::vector<rocblas_int>{-1});

    CHECK_ROCBLAS(rocblas_ssyrk(handle.get(), rocblas_fill_lower, rocblas_operation_none, n, k, &alpha, d_g.get(), n,
                                &beta, d_a.get(), n));
    CHECK_ROCBLAS(rocsolver_spotrf(handle.get(), rocblas_fill_lower, n, d_a.get(), n, d_info.get()));
    const rocblas_int info = d_info.download()[0];
    if (info != 0) {
        printf("  rocsolver_spotrf reported info=%d\n", info);
        return finish_test(name, 1);
    }
    CHECK_ROCBLAS(rocsolver_spotrs(handle.get(), rocblas_fill_lower, n, 1, d_a.get(), n, d_x.get(), n));

    const std::vector<float> x = d_x.download();
    int errors = 0;
    for (int i = 0; i < n; i++) {
        if (!(std::fabs(static_cast<double>(x[i]) - x_expected[i]) <= tolerance)) {
            printf("  x[%d] expected %g, got %g\n", i, x_expected[i], x[i]);
            errors++;
        }
    }
    return finish_test(name, errors);
}

// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
large_k_syrk_cholesky.cpp -- rocSOLVER can factorize a matrix built by large-k SYRK.

Builds an SPD matrix with an explicit k=600 SYRK, factorizes it with
rocsolver_spotrf, and checks that L * L^T reproduces the matrix.
*/

#include "syrk_common.h"

#include <cmath>
#include <rocsolver/rocsolver.h>

int main() {
    const char* name = "large_k_syrk_cholesky";
    log_test_start(name, "Cholesky factorization of a k=600 SYRK result");

    const int n = 128;
    const int k = 600;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const Handle handle;

    const std::vector<float> g = random_matrix(static_cast<size_t>(n) * k, 12345);
    const std::vector<float> before = canary_matrix(static_cast<size_t>(n) * n);
    const DeviceBuffer<float> d_g(g);
    const DeviceBuffer<float> d_a(before);
    const DeviceBuffer<rocblas_int> d_info(std::vector<rocblas_int>{-1});

    CHECK_ROCBLAS(rocblas_ssyrk(handle.get(), rocblas_fill_lower, rocblas_operation_none, n, k, &alpha, d_g.get(), n,
                                &beta, d_a.get(), n));
    const std::vector<float> a = d_a.download();
    const Reference ref = syrk_reference(rocblas_operation_none, n, k, g.data(), n);
    int errors = count_value_errors("SYRK", rocblas_fill_lower, Diagonal::include, ref, a.data(), n);
    errors += count_unselected_changes("SYRK", rocblas_fill_lower, n, before.data(), a.data(), n);

    CHECK_ROCBLAS(rocsolver_spotrf(handle.get(), rocblas_fill_lower, n, d_a.get(), n, d_info.get()));
    const rocblas_int info = d_info.download()[0];
    if (info != 0) {
        printf("  rocsolver_spotrf reported info=%d\n", info);
        return finish_test(name, errors + 1);
    }

    const std::vector<float> l = d_a.download();
    for (int j = 0; j < n; j++) {
        for (int i = j; i < n; i++) {
            double sum = 0.0;
            for (int p = 0; p <= j; p++) {
                sum += static_cast<double>(l[i + static_cast<size_t>(p) * n]) * l[j + static_cast<size_t>(p) * n];
            }
            const size_t idx = i + static_cast<size_t>(j) * n;
            if (!(std::fabs(sum - ref.value[idx]) <= 1e-4 * ref.magnitude[idx])) {
                printf("  L*L^T [%d,%d] expected %g, got %g\n", i, j, ref.value[idx], sum);
                errors++;
            }
        }
    }
    return finish_test(name, errors);
}

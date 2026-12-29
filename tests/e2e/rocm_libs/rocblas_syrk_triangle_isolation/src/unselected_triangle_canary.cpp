// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
unselected_triangle_canary.cpp -- SYRK leaves everything outside its triangle alone.

Fills a padded matrix with per-element canary values, then checks that the
unselected triangle and the padding are bitwise unchanged and that the selected
triangle holds the right result. Covers both triangles and both transpose modes.
*/

#include "syrk_common.h"

int main() {
    const char* name = "unselected_triangle_canary";
    log_test_start(name, "Unselected triangle and padding stay unchanged");

    const int n = 20;
    const int ldc = n + 7;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const Handle handle;
    int errors = 0;

    for (int k : {499, 500, 501, 805, 5000}) {
        for (rocblas_operation trans : {rocblas_operation_none, rocblas_operation_transpose}) {
            const bool no_trans = trans == rocblas_operation_none;
            const int lda = no_trans ? n : k;
            const std::vector<float> a = random_matrix(static_cast<size_t>(n) * k, 100 + k);
            const DeviceBuffer<float> d_a(a);
            const Reference ref = syrk_reference(trans, n, k, a.data(), lda);

            for (rocblas_fill uplo : {rocblas_fill_lower, rocblas_fill_upper}) {
                const std::string label = "k=" + std::to_string(k) + (no_trans ? " no-trans" : " trans");
                const std::vector<float> before = canary_matrix(static_cast<size_t>(ldc) * n);
                const DeviceBuffer<float> d_c(before);
                CHECK_ROCBLAS(rocblas_ssyrk(handle.get(), uplo, trans, n, k, &alpha, d_a.get(), lda, &beta, d_c.get(),
                                            ldc));
                const std::vector<float> result = d_c.download();
                errors += count_value_errors(label, uplo, Diagonal::include, ref, result.data(), ldc);
                errors += count_unselected_changes(label, uplo, n, before.data(), result.data(), ldc);
            }
        }
    }
    return finish_test(name, errors);
}

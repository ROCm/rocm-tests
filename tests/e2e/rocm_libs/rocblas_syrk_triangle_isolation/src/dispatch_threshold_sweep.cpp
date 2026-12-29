// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
dispatch_threshold_sweep.cpp -- SYRK results on both sides of the k = 500 dispatch threshold.
*/

#include "syrk_common.h"

int main() {
    const char* name = "dispatch_threshold_sweep";
    log_test_start(name, "SYRK matches the CPU reference below, at, and above k=500");

    const int n = 50;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const Handle handle;
    int errors = 0;

    for (int k : {499, 500, 501, 805, 5000}) {
        const std::vector<float> a = random_matrix(static_cast<size_t>(n) * k, 123 + k);
        const DeviceBuffer<float> d_a(a);
        const Reference ref = syrk_reference(rocblas_operation_none, n, k, a.data(), n);

        for (rocblas_fill uplo : {rocblas_fill_lower, rocblas_fill_upper}) {
            const std::string label = "k=" + std::to_string(k);
            const std::vector<float> before = canary_matrix(static_cast<size_t>(n) * n);
            const DeviceBuffer<float> d_c(before);
            CHECK_ROCBLAS(rocblas_ssyrk(handle.get(), uplo, rocblas_operation_none, n, k, &alpha, d_a.get(), n, &beta,
                                        d_c.get(), n));
            const std::vector<float> result = d_c.download();
            errors += count_value_errors(label, uplo, Diagonal::include, ref, result.data(), n);
            errors += count_unselected_changes(label, uplo, n, before.data(), result.data(), n);
        }
    }
    return finish_test(name, errors);
}

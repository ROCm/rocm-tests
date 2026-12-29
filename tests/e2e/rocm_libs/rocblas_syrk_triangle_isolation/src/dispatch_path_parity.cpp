// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
dispatch_path_parity.cpp -- Both SYRK dispatch paths give the same result for the same input.

Computes one k=600 product twice: in a single call (above the k=500 threshold),
and as two accumulated k=300 calls (below it). Both must match one reference.
*/

#include "syrk_common.h"

int main() {
    const char* name = "dispatch_path_parity";
    log_test_start(name, "One k=600 SYRK equals two accumulated k=300 SYRKs");

    const int n = 50;
    const int half_k = 300;
    const int k = 2 * half_k;
    const float one = 1.0f;
    const float zero = 0.0f;
    const Handle handle;
    int errors = 0;

    const std::vector<float> a = random_matrix(static_cast<size_t>(n) * k, 222);
    const DeviceBuffer<float> d_a(a);
    const float* d_a_second_half = d_a.get() + static_cast<size_t>(n) * half_k;
    const Reference ref = syrk_reference(rocblas_operation_none, n, k, a.data(), n);
    const std::vector<float> before = canary_matrix(static_cast<size_t>(n) * n);

    for (rocblas_fill uplo : {rocblas_fill_lower, rocblas_fill_upper}) {
        const DeviceBuffer<float> d_single(before);
        const DeviceBuffer<float> d_split(before);
        CHECK_ROCBLAS(rocblas_ssyrk(handle.get(), uplo, rocblas_operation_none, n, k, &one, d_a.get(), n, &zero,
                                    d_single.get(), n));
        CHECK_ROCBLAS(rocblas_ssyrk(handle.get(), uplo, rocblas_operation_none, n, half_k, &one, d_a.get(), n, &zero,
                                    d_split.get(), n));
        CHECK_ROCBLAS(rocblas_ssyrk(handle.get(), uplo, rocblas_operation_none, n, half_k, &one, d_a_second_half, n,
                                    &one, d_split.get(), n));

        const std::vector<float> single = d_single.download();
        const std::vector<float> split = d_split.download();
        errors += count_value_errors("single k=600", uplo, Diagonal::include, ref, single.data(), n);
        errors += count_unselected_changes("single k=600", uplo, n, before.data(), single.data(), n);
        errors += count_value_errors("split 2 x k=300", uplo, Diagonal::include, ref, split.data(), n);
        errors += count_unselected_changes("split 2 x k=300", uplo, n, before.data(), split.data(), n);
    }
    return finish_test(name, errors);
}

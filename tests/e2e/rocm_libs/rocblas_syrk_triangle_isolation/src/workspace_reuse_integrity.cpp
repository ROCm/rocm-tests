// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
workspace_reuse_integrity.cpp -- Reusing a handle's workspace does not leak earlier data.

Issues SYRK calls of varying size, triangle, and input through one handle, so
values left in the workspace by an earlier call would show up as mismatches.
*/

#include "syrk_common.h"

int main() {
    const char* name = "workspace_reuse_integrity";
    log_test_start(name, "Repeated SYRK through one handle with changing inputs");

    const int sizes[][2] = {{50, 550}, {80, 800}, {30, 520}, {64, 600}};
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const Handle handle;
    int errors = 0;

    for (int call = 0; call < 24; call++) {
        const int n = sizes[call % 4][0];
        const int k = sizes[call % 4][1];
        const rocblas_fill uplo = (call / 4) % 2 == 0 ? rocblas_fill_lower : rocblas_fill_upper;
        const std::string label = "call " + std::to_string(call);

        const std::vector<float> a = random_matrix(static_cast<size_t>(n) * k, 4200 + call);
        const std::vector<float> before = canary_matrix(static_cast<size_t>(n) * n);
        const DeviceBuffer<float> d_a(a);
        const DeviceBuffer<float> d_c(before);
        CHECK_ROCBLAS(rocblas_ssyrk(handle.get(), uplo, rocblas_operation_none, n, k, &alpha, d_a.get(), n, &beta,
                                    d_c.get(), n));

        const std::vector<float> result = d_c.download();
        const Reference ref = syrk_reference(rocblas_operation_none, n, k, a.data(), n);
        errors += count_value_errors(label, uplo, Diagonal::include, ref, result.data(), n);
        errors += count_unselected_changes(label, uplo, n, before.data(), result.data(), n);
    }
    return finish_test(name, errors);
}

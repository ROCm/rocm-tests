// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
tc5_workspace_integrity.cpp -- Workspace Integrity Test for rocBLAS SYRK.

Ported from:   https://github.com/AMD-Internal/AIGQA-Tests/tree/main/test_contents/cust_defect_tests/rocblas_syrk_triangle_isolation
Upstream ref:  AIGQA-Tests private source withheld; approval recorded
Ported on:     2026-12-03
OSS license:   MIT

TC-5: Workspace Integrity Test
Verify internal workspace doesn't leak stale values across repeated calls
*/

#include "syrk_common.h"

int main(int argc, char** argv) {
    log_test_start("TC-5", "Workspace Integrity: No stale workspace leakage");
    print_rocm_info();

    int n = 50;
    int k = 550;  // Triggers GEMM-based path (k >= 500)
    int iterations = 10;
    float alpha = 1.0f;
    float beta = 0.0f;
    float sentinel = -1.0f;

    // Parse arguments
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--iterations" && i + 1 < argc) {
            iterations = std::atoi(argv[i + 1]);
        }
    }

    log_section("Configuration");
    log_info("Matrix size: n=%d, k=%d (uses GEMM-based path)", n, k);
    log_info("Test iterations: %d", iterations);
    log_info("Purpose: Detect workspace buffer reuse corruption");

    // Allocate
    float* h_A = allocate_pinned_host_matrix((size_t)n * k);
    float* h_C = allocate_pinned_host_matrix((size_t)n * n);
    float* d_A = allocate_device_matrix((size_t)n * k);
    float* d_C = allocate_device_matrix((size_t)n * n);

    generate_random_matrix(h_A, n, k, 42);
    CHECK_HIP(hipMemcpy(d_A, h_A, (size_t)n * k * sizeof(float), hipMemcpyHostToDevice));

    rocblas_handle handle;
    CHECK_ROCBLAS(rocblas_create_handle(&handle));

    log_section("Running repeated SYRK calls");
    bool passed = true;

    for (int iter = 0; iter < iterations && passed; iter++) {
        // Fill with sentinel
        fill_sentinel_float(d_C, (size_t)n * n, sentinel);

        // Run SYRK
        CHECK_ROCBLAS(rocblas_ssyrk(handle, rocblas_fill_lower, rocblas_operation_none,
                                    n, k, &alpha, d_A, n, &beta, d_C, n));

        // Copy result
        CHECK_HIP(hipMemcpy(h_C, d_C, (size_t)n * n * sizeof(float), hipMemcpyDeviceToHost));

        // Verify unselected triangle (upper) remains sentinel
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < j; i++) {
                if (h_C[i + j * n] != sentinel) {
                    log_error("Iteration %d: Unselected triangle[%d,%d] corrupted: %f (expected %f)",
                             iter, i, j, h_C[i + j * n], sentinel);
                    passed = false;
                    break;
                }
            }
            if (!passed) break;
        }

        if (iter % 5 == 0) {
            log_info("  Completed iteration %d/%d - PASS", iter, iterations);
        }
    }

    log_section("Results");
    if (passed) {
        log_info("No workspace leakage detected over %d iterations", iterations);
    }

    // Cleanup
    free_device_matrix(d_A);
    free_device_matrix(d_C);
    free_pinned_host_matrix(h_A);
    free_pinned_host_matrix(h_C);
    CHECK_ROCBLAS(rocblas_destroy_handle(handle));

    log_test_end("TC-5", passed);
    return passed ? 0 : 1;
}

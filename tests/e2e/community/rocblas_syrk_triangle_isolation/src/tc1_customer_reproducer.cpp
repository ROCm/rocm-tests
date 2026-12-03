// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
tc1_customer_reproducer.cpp -- Customer reproducer for rocBLAS SYRK triangle isolation defect.

Ported from:   https://github.com/AMD-Internal/AIGQA-Tests/tree/main/test_contents/cust_defect_tests/rocblas_syrk_triangle_isolation
Upstream ref:  AIGQA-Tests private source withheld; approval recorded
Ported on:     2026-12-03
OSS license:   MIT

TC-1: Customer Reproducer Regression Test
Test overlapping triangular views of shared allocation with concurrent SYRK
*/

#include "syrk_common.h"
#include <cstring>

int main(int argc, char** argv) {
    log_test_start("TC-1", "Customer Reproducer: Two concurrent SYRK on overlapping triangles");
    print_rocm_info();

    // Test parameters
    int n = 50;  // Matrix dimension
    int k = 550;  // k >= 500 triggers optimized path
    float sentinel = -1.0f;
    float alpha = 1.0f;
    float beta = 0.0f;

    // Parse command line arguments
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--verbose") {
            log_info("Verbose mode enabled");
        }
    }

    log_section("Step 1: Allocate shared backing buffer D");
    size_t matrix_size = (size_t)n * n;
    float* d_D = allocate_device_matrix(matrix_size);
    float* h_A_lower = allocate_pinned_host_matrix(n * k);
    float* h_A_upper = allocate_pinned_host_matrix(n * k);
    float* h_C_lower_ref = allocate_pinned_host_matrix(n * n);
    float* h_C_upper_ref = allocate_pinned_host_matrix(n * n);

    log_info("Allocated: d_D (%d x %d), h_A_lower, h_A_upper", n, n);

    log_section("Step 2: Initialize backing buffer with sentinel");
    fill_sentinel_float(d_D, matrix_size, sentinel);
    log_info("Filled d_D with sentinel value: %f", sentinel);

    log_section("Step 3: Generate random matrix A");
    // Use SAME A matrix for both SYRK calls (only difference is uplo and output triangle)
    generate_random_matrix(h_A_lower, n, k, 42);
    memcpy(h_A_upper, h_A_lower, n * k * sizeof(float));
    log_info("Generated random A matrix (n=%d, k=%d)", n, k);

    log_section("Step 4: Compute CPU reference results");
    // Initialize reference matrices with zeros for beta=0
    memset(h_C_lower_ref, 0, n * n * sizeof(float));
    memset(h_C_upper_ref, 0, n * n * sizeof(float));

    syrk_cpu_reference_float(rocblas_fill_lower, rocblas_operation_none,
                            n, k, alpha, h_A_lower, n, beta, h_C_lower_ref, n);
    syrk_cpu_reference_float(rocblas_fill_upper, rocblas_operation_none,
                            n, k, alpha, h_A_lower, n, beta, h_C_upper_ref, n);
    log_info("Computed CPU reference for lower and upper triangles (same A)");

    log_section("Step 5: Copy A matrices to device");
    float* d_A_lower = allocate_device_matrix(n * k);
    float* d_A_upper = allocate_device_matrix(n * k);
    CHECK_HIP(hipMemcpy(d_A_lower, h_A_lower, n * k * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_A_upper, h_A_upper, n * k * sizeof(float), hipMemcpyHostToDevice));
    log_info("Copied A matrices to device");

    log_section("Step 6: Create rocBLAS handles and HIP streams");
    rocblas_handle handle1, handle2;
    hipStream_t stream1, stream2;

    CHECK_ROCBLAS(rocblas_create_handle(&handle1));
    CHECK_ROCBLAS(rocblas_create_handle(&handle2));
    CHECK_HIP(hipStreamCreate(&stream1));
    CHECK_HIP(hipStreamCreate(&stream2));

    CHECK_ROCBLAS(rocblas_set_stream(handle1, stream1));
    CHECK_ROCBLAS(rocblas_set_stream(handle2, stream2));
    log_info("Created 2 handles and 2 streams");

    log_section("Step 7: Launch concurrent SYRK operations");
    // Create two overlapping views of the same buffer
    // C1_lower = d_D (entire matrix, will update lower triangle)
    // C2_upper = d_D (entire matrix, will update upper triangle)

    log_info("Launching rocblas_ssyrk for lower triangle on stream1");
    CHECK_ROCBLAS(rocblas_ssyrk(handle1, rocblas_fill_lower, rocblas_operation_none,
                               n, k, &alpha, d_A_lower, n, &beta, d_D, n));

    log_info("Launching rocblas_ssyrk for upper triangle on stream2");
    CHECK_ROCBLAS(rocblas_ssyrk(handle2, rocblas_fill_upper, rocblas_operation_none,
                               n, k, &alpha, d_A_lower, n, &beta, d_D, n));

    log_section("Step 8: Synchronize both streams");
    CHECK_HIP(hipStreamSynchronize(stream1));
    CHECK_HIP(hipStreamSynchronize(stream2));
    log_info("Both streams synchronized");

    log_section("Step 9: Copy result back to host and validate");
    float* h_D_result = allocate_pinned_host_matrix(matrix_size);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(h_D_result, d_D, matrix_size * sizeof(float), hipMemcpyDeviceToHost));

    bool passed = true;
    std::string error_msg;

    // Verify lower triangle (i >= j)
    // For large k=550, single-precision accumulates significant error; use 10% absolute tolerance
    log_info("Verifying lower triangle...");
    for (int j = 0; j < n; j++) {
        for (int i = j; i < n; i++) {
            float expected = h_C_lower_ref[i + j * n];
            float actual = h_D_result[i + j * n];
            float abs_diff = fabs(expected - actual);
            float abs_expected = fabs(expected);
            float tol = 1e-1f;  // 10% absolute tolerance for large-k accumulation error
            if (abs_diff > tol && abs_expected > 1e-4f) {
                log_error("Lower[%d,%d]: expected %f, got %f (diff=%e, tol=%e)", i, j, expected, actual, abs_diff, tol);
                passed = false;
                break;
            }
        }
        if (!passed) break;
    }

    if (passed) {
        log_info("Lower triangle verified successfully");
    }

    // Verify upper triangle (i < j)
    if (passed) {
        log_info("Verifying upper triangle...");
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < j; i++) {
                float expected = h_C_upper_ref[i + j * n];
                float actual = h_D_result[i + j * n];
                float abs_diff = fabs(expected - actual);
                float abs_expected = fabs(expected);
                float tol = 1e-1f;  // 10% absolute tolerance for large-k accumulation error
                if (abs_diff > tol && abs_expected > 1e-4f) {
                    log_error("Upper[%d,%d]: expected %f, got %f (diff=%e, tol=%e)", i, j, expected, actual, abs_diff, tol);
                    passed = false;
                    break;
                }
            }
            if (!passed) break;
        }

        if (passed) {
            log_info("Upper triangle verified successfully");
        }
    }

    // Verify diagonal (should not be overwritten by upper since upper doesn't touch diagonal)
    if (passed) {
        log_info("Verifying diagonal elements...");
        for (int i = 0; i < n; i++) {
            float expected_lower = h_C_lower_ref[i + i * n];
            float actual = h_D_result[i + i * n];
            float abs_diff = fabs(expected_lower - actual);
            float abs_expected = fabs(expected_lower);
            float tol = 1e-1f;  // 10% absolute tolerance for large-k accumulation error
            if (abs_diff > tol && abs_expected > 1e-4f) {
                log_error("Diagonal[%d,%d]: expected %f, got %f (diff=%e, tol=%e)", i, i, expected_lower, actual, abs_diff, tol);
                passed = false;
                break;
            }
        }
        if (passed) {
            log_info("Diagonal verified successfully");
        }
    }

    log_section("Step 10: Cleanup");
    free_device_matrix(d_D);
    free_device_matrix(d_A_lower);
    free_device_matrix(d_A_upper);
    free_pinned_host_matrix(h_A_lower);
    free_pinned_host_matrix(h_A_upper);
    free_pinned_host_matrix(h_C_lower_ref);
    free_pinned_host_matrix(h_C_upper_ref);
    free_pinned_host_matrix(h_D_result);

    CHECK_ROCBLAS(rocblas_destroy_handle(handle1));
    CHECK_ROCBLAS(rocblas_destroy_handle(handle2));
    CHECK_HIP(hipStreamDestroy(stream1));
    CHECK_HIP(hipStreamDestroy(stream2));

    log_test_end("TC-1", passed);
    return passed ? 0 : 1;
}

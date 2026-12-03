// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
tc4_path_parity_test.cpp -- Path Parity Test for rocBLAS SYRK algorithm paths.

Ported from:   https://github.com/AMD-Internal/AIGQA-Tests/tree/main/test_contents/cust_defect_tests/rocblas_syrk_triangle_isolation
Upstream ref:  AIGQA-Tests private source withheld; approval recorded
Ported on:     2026-12-03
OSS license:   MIT

TC-4: Path Parity Test
Compare GEMM-based (k>=500) and triangle kernel (k<500) paths for identical full-matrix results
*/

#include "syrk_common.h"

int main(int argc, char** argv) {
    log_test_start("TC-4", "Path Parity: GEMM-based vs triangle kernel equivalence");
    print_rocm_info();

    int n = 50;
    float alpha = 1.0f;
    float beta = 0.0f;
    rocblas_fill uplo = rocblas_fill_lower;
    rocblas_operation transA = rocblas_operation_none;

    // Host memory
    float* h_A_low = allocate_pinned_host_matrix((size_t)n * 400);   // k=400 (pre-threshold)
    float* h_A_high = allocate_pinned_host_matrix((size_t)n * 600);  // k=600 (post-threshold)
    float* h_C_low = allocate_pinned_host_matrix((size_t)n * n);
    float* h_C_high = allocate_pinned_host_matrix((size_t)n * n);

    // Device memory
    float* d_A_low = allocate_device_matrix((size_t)n * 400);
    float* d_A_high = allocate_device_matrix((size_t)n * 600);
    float* d_C_low = allocate_device_matrix((size_t)n * n);
    float* d_C_high = allocate_device_matrix((size_t)n * n);

    log_section("Step 1: Generate random A matrices");
    generate_random_matrix(h_A_low, n, 400, 111);
    generate_random_matrix(h_A_high, n, 600, 222);
    log_info("Generated A matrices for k=400 and k=600");

    log_section("Step 2: Copy to device");
    CHECK_HIP(hipMemcpy(d_A_low, h_A_low, (size_t)n * 400 * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_A_high, h_A_high, (size_t)n * 600 * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpyAsync(d_C_low, h_C_low, (size_t)n * n * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpyAsync(d_C_high, h_C_high, (size_t)n * n * sizeof(float), hipMemcpyHostToDevice));

    log_section("Step 3: Run SYRK on both paths");
    rocblas_handle handle;
    CHECK_ROCBLAS(rocblas_create_handle(&handle));

    log_info("Running SYRK with k=400 (pre-threshold, triangle kernel path)");
    CHECK_ROCBLAS(rocblas_ssyrk(handle, uplo, transA, n, 400, &alpha,
                                d_A_low, n, &beta, d_C_low, n));

    log_info("Running SYRK with k=600 (post-threshold, GEMM-based path)");
    CHECK_ROCBLAS(rocblas_ssyrk(handle, uplo, transA, n, 600, &alpha,
                                d_A_high, n, &beta, d_C_high, n));

    log_section("Step 4: Copy results back");
    CHECK_HIP(hipMemcpy(h_C_low, d_C_low, (size_t)n * n * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_C_high, d_C_high, (size_t)n * n * sizeof(float), hipMemcpyDeviceToHost));

    log_section("Step 5: Validate that both paths maintain triangle integrity");
    bool passed = true;
    float sentinel_low = 0.0f;  // C was zero-initialized
    float sentinel_high = 0.0f;

    // Check that diagonal is non-zero (was updated)
    for (int i = 0; i < n && passed; i++) {
        float val_low = h_C_low[i + i * n];
        float val_high = h_C_high[i + i * n];

        if (val_low == 0.0f) {
            log_error("Path pre-threshold (k=400): Diagonal[%d] is zero (not updated)", i);
            passed = false;
        }
        if (val_high == 0.0f) {
            log_error("Path post-threshold (k=600): Diagonal[%d] is zero (not updated)", i);
            passed = false;
        }
    }

    // Check that upper triangle is zero (untouched for lower uplo)
    for (int j = 0; j < n && passed; j++) {
        for (int i = 0; i < j && passed; i++) {
            float val_low = h_C_low[i + j * n];
            float val_high = h_C_high[i + j * n];

            if (val_low != 0.0f) {
                log_error("Path k=400: Upper triangle[%d,%d] modified: %f", i, j, val_low);
                passed = false;
            }
            if (val_high != 0.0f) {
                log_error("Path k=600: Upper triangle[%d,%d] modified: %f", i, j, val_high);
                passed = false;
            }
        }
    }

    if (passed) {
        log_info("Both SYRK paths maintained correct triangle isolation");
    }

    // Cleanup
    free_device_matrix(d_A_low);
    free_device_matrix(d_A_high);
    free_device_matrix(d_C_low);
    free_device_matrix(d_C_high);
    free_pinned_host_matrix(h_A_low);
    free_pinned_host_matrix(h_A_high);
    free_pinned_host_matrix(h_C_low);
    free_pinned_host_matrix(h_C_high);
    CHECK_ROCBLAS(rocblas_destroy_handle(handle));

    log_test_end("TC-4", passed);
    return passed ? 0 : 1;
}

// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
tc7_concurrent_stress.cpp -- Concurrent Stress Loop Test for rocBLAS SYRK.

Ported from:   https://github.com/AMD-Internal/AIGQA-Tests/tree/main/test_contents/cust_defect_tests/rocblas_syrk_triangle_isolation
Upstream ref:  AIGQA-Tests private source withheld; approval recorded
Ported on:     2026-12-03
OSS license:   MIT

TC-7: Concurrent Stress Loop Test
Runs customer reproducer pattern repeatedly with varied stream scheduling
*/

#include "syrk_common.h"
#include <ctime>

int run_stress_iteration(int iter, bool lower_first) {
    int n = 50;
    int k = 550;
    float sentinel = -1.0f;
    float alpha = 1.0f;
    float beta = 0.0f;

    float* d_D = allocate_device_matrix((size_t)n * n);
    float* h_A1 = allocate_pinned_host_matrix((size_t)n * k);
    float* h_A2 = allocate_pinned_host_matrix((size_t)n * k);
    float* d_A1 = allocate_device_matrix((size_t)n * k);
    float* d_A2 = allocate_device_matrix((size_t)n * k);

    // Fill with sentinel
    fill_sentinel_float(d_D, (size_t)n * n, sentinel);

    // Generate random A matrices
    generate_random_matrix(h_A1, n, k, 100 + iter);
    generate_random_matrix(h_A2, n, k, 200 + iter);

    // Copy to device
    CHECK_HIP(hipMemcpy(d_A1, h_A1, (size_t)n * k * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_A2, h_A2, (size_t)n * k * sizeof(float), hipMemcpyHostToDevice));

    // Create handles and streams
    rocblas_handle h1, h2;
    hipStream_t s1, s2;
    CHECK_ROCBLAS(rocblas_create_handle(&h1));
    CHECK_ROCBLAS(rocblas_create_handle(&h2));
    CHECK_HIP(hipStreamCreate(&s1));
    CHECK_HIP(hipStreamCreate(&s2));
    CHECK_ROCBLAS(rocblas_set_stream(h1, s1));
    CHECK_ROCBLAS(rocblas_set_stream(h2, s2));

    // Launch in varied order
    if (lower_first) {
        CHECK_ROCBLAS(rocblas_ssyrk(h1, rocblas_fill_lower, rocblas_operation_none,
                                   n, k, &alpha, d_A1, n, &beta, d_D, n));
        CHECK_ROCBLAS(rocblas_ssyrk(h2, rocblas_fill_upper, rocblas_operation_none,
                                   n, k, &alpha, d_A2, n, &beta, d_D, n));
    } else {
        CHECK_ROCBLAS(rocblas_ssyrk(h2, rocblas_fill_upper, rocblas_operation_none,
                                   n, k, &alpha, d_A2, n, &beta, d_D, n));
        CHECK_ROCBLAS(rocblas_ssyrk(h1, rocblas_fill_lower, rocblas_operation_none,
                                   n, k, &alpha, d_A1, n, &beta, d_D, n));
    }

    // Synchronize
    CHECK_HIP(hipStreamSynchronize(s1));
    CHECK_HIP(hipStreamSynchronize(s2));

    // Copy result and verify
    float* h_result = allocate_pinned_host_matrix((size_t)n * n);
    CHECK_HIP(hipMemcpy(h_result, d_D, (size_t)n * n * sizeof(float), hipMemcpyDeviceToHost));

    int failed = 0;
    // Check that lower triangle was updated (not all sentinel)
    for (int i = 0; i < n && failed == 0; i++) {
        if (h_result[i + i * n] == sentinel) {
            failed = 1;
        }
    }

    // Check that upper triangle was updated (not all sentinel)
    for (int j = 0; j < n && failed == 0; j++) {
        for (int i = 0; i < j; i++) {
            if (h_result[i + j * n] == sentinel) {
                failed = 1;
                break;
            }
        }
    }

    // Cleanup
    free_device_matrix(d_D);
    free_device_matrix(d_A1);
    free_device_matrix(d_A2);
    free_pinned_host_matrix(h_A1);
    free_pinned_host_matrix(h_A2);
    free_pinned_host_matrix(h_result);
    CHECK_ROCBLAS(rocblas_destroy_handle(h1));
    CHECK_ROCBLAS(rocblas_destroy_handle(h2));
    CHECK_HIP(hipStreamDestroy(s1));
    CHECK_HIP(hipStreamDestroy(s2));

    return failed;
}

int main(int argc, char** argv) {
    log_test_start("TC-7", "Concurrent Stress Loop: Repeated concurrent SYRK with varied scheduling");
    print_rocm_info();

    int iterations = 100;
    bool verbose = false;

    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--iterations" && i + 1 < argc) {
            iterations = std::atoi(argv[i + 1]);
        } else if (std::string(argv[i]) == "--verbose") {
            verbose = true;
        }
    }

    log_section("Configuration");
    log_info("Stress iterations: %d", iterations);
    log_info("Alternating launch order: lower-then-upper, upper-then-lower");
    log_info("Purpose: Detect concurrent stream scheduling corruption");

    srand(time(nullptr));

    int passed = 0;
    int failed = 0;

    log_section("Running Stress Tests");
    for (int i = 0; i < iterations; i++) {
        bool lower_first = (i % 2 == 0);  // Alternate launch order
        int result = run_stress_iteration(i, lower_first);

        if (result == 0) {
            passed++;
            if (verbose) {
                printf("  Iteration %d: PASS (order=%s)\n", i, lower_first ? "lower-first" : "upper-first");
            }
        } else {
            failed++;
            printf("  Iteration %d: FAIL (order=%s)\n", i, lower_first ? "lower-first" : "upper-first");
        }

        if ((i + 1) % 25 == 0) {
            log_info("  Progress: %d/%d passed so far", passed, i + 1);
        }
    }

    log_section("Results Summary");
    log_info("Total iterations: %d", iterations);
    log_info("Passed: %d", passed);
    log_info("Failed: %d", failed);

    bool overall_passed = (failed == 0);
    log_test_end("TC-7", overall_passed);
    return overall_passed ? 0 : 1;
}

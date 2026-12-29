// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
tc8_batched_variants.cpp -- Batched and Strided-Batched SYRK Variants for rocBLAS.


TC-8: Batched and Strided-Batched SYRK Variants
Validates batch and strided-batch modes maintain per-batch isolation
*/

#include "syrk_common.h"

int test_batched_case(int n, int k, int batch_size, bool is_strided) {
    float alpha = 1.0f;
    float beta = 0.0f;
    float sentinel = -1.0f;

    size_t a_size = (size_t)n * k;
    size_t c_size = (size_t)n * n;

    rocblas_handle handle;
    CHECK_ROCBLAS(rocblas_create_handle(&handle));

    int failed = 0;

    if (is_strided) {
        // Contiguous allocation for rocblas_ssyrk_strided_batched
        float* d_A = allocate_device_matrix(a_size * batch_size);
        float* d_C = allocate_device_matrix(c_size * batch_size);
        float* h_result = allocate_pinned_host_matrix(c_size * batch_size);

        for (int b = 0; b < batch_size; b++) {
            float* h_A = allocate_pinned_host_matrix(a_size);
            generate_random_matrix(h_A, n, k, 50 + b);
            CHECK_HIP(hipMemcpy(d_A + b * a_size, h_A, a_size * sizeof(float), hipMemcpyHostToDevice));
            fill_sentinel_float(d_C + b * c_size, c_size, sentinel);
            free_pinned_host_matrix(h_A);
        }

        rocblas_status status = rocblas_ssyrk_strided_batched(
            handle, rocblas_fill_lower, rocblas_operation_none,
            n, k, &alpha,
            d_A, n, (rocblas_stride)a_size,
            &beta, d_C, n, (rocblas_stride)c_size,
            batch_size
        );
        if (status != rocblas_status_success) {
            log_error("rocblas_ssyrk_strided_batched failed with status %d", (int)status);
            failed = 1;
        }

        hipError_t hip_err = hipDeviceSynchronize();
        if (hip_err != hipSuccess) {
            log_error("hipDeviceSynchronize failed: %s", hipGetErrorString(hip_err));
            failed = 1;
        }

        if (!failed) {
            CHECK_HIP(hipMemcpy(h_result, d_C, c_size * batch_size * sizeof(float), hipMemcpyDeviceToHost));
            for (int b = 0; b < batch_size; b++) {
                float* h_C = h_result + b * c_size;
                bool lower_updated = false;
                for (int i = 0; i < n && !lower_updated; i++) {
                    if (h_C[i + i * n] != sentinel) {
                        lower_updated = true;
                    }
                }
                if (!lower_updated) {
                    failed++;
                }
                for (int j = 0; j < n; j++) {
                    for (int i = 0; i < j; i++) {
                        if (h_C[i + j * n] != sentinel) {
                            failed++;
                            break;
                        }
                    }
                    if (failed > 0) break;
                }
            }
        }

        free_device_matrix(d_A);
        free_device_matrix(d_C);
        free_pinned_host_matrix(h_result);
        CHECK_ROCBLAS(rocblas_destroy_handle(handle));
        return failed == 0 ? 0 : 1;
    }

    // Allocate batch matrices as separate buffers for rocblas_ssyrk_batched
    std::vector<float*> d_A_batch(batch_size);
    std::vector<float*> d_C_batch(batch_size);
    std::vector<float*> h_result(batch_size);

    for (int b = 0; b < batch_size; b++) {
        d_A_batch[b] = allocate_device_matrix(a_size);
        d_C_batch[b] = allocate_device_matrix(c_size);
        h_result[b] = allocate_pinned_host_matrix(c_size);

        float* h_A = allocate_pinned_host_matrix(a_size);
        generate_random_matrix(h_A, n, k, 50 + b);
        CHECK_HIP(hipMemcpy(d_A_batch[b], h_A, a_size * sizeof(float), hipMemcpyHostToDevice));
        fill_sentinel_float(d_C_batch[b], c_size, sentinel);
        free_pinned_host_matrix(h_A);
    }

    // rocblas_ssyrk_batched expects device arrays of device pointers
    float** d_A_ptr_array = nullptr;
    float** d_C_ptr_array = nullptr;
    CHECK_HIP(hipMalloc(&d_A_ptr_array, batch_size * sizeof(float*)));
    CHECK_HIP(hipMalloc(&d_C_ptr_array, batch_size * sizeof(float*)));
    CHECK_HIP(hipMemcpy(d_A_ptr_array, d_A_batch.data(), batch_size * sizeof(float*), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_C_ptr_array, d_C_batch.data(), batch_size * sizeof(float*), hipMemcpyHostToDevice));

    int batched_failed = 0;
    rocblas_status status = rocblas_ssyrk_batched(
        handle, rocblas_fill_lower, rocblas_operation_none,
        n, k, &alpha,
        (const float* const*)d_A_ptr_array, n,
        &beta, d_C_ptr_array, n,
        batch_size
    );
    if (status != rocblas_status_success) {
        log_error("rocblas_ssyrk_batched failed with status %d", (int)status);
        batched_failed = 1;
    }

    hipError_t hip_err = hipDeviceSynchronize();
    if (hip_err != hipSuccess) {
        log_error("hipDeviceSynchronize failed: %s", hipGetErrorString(hip_err));
        batched_failed = 1;
    }

    CHECK_HIP(hipFree(d_A_ptr_array));
    CHECK_HIP(hipFree(d_C_ptr_array));

    if (batched_failed) {
        for (int b = 0; b < batch_size; b++) {
            free_device_matrix(d_A_batch[b]);
            free_device_matrix(d_C_batch[b]);
            free_pinned_host_matrix(h_result[b]);
        }
        CHECK_ROCBLAS(rocblas_destroy_handle(handle));
        return 1;
    }

    // Verify each batch item
    for (int b = 0; b < batch_size; b++) {
        CHECK_HIP(hipMemcpy(h_result[b], d_C_batch[b], c_size * sizeof(float), hipMemcpyDeviceToHost));

        bool lower_updated = false;
        for (int i = 0; i < n && !lower_updated; i++) {
            if (h_result[b][i + i * n] != sentinel) {
                lower_updated = true;
            }
        }

        if (!lower_updated) {
            failed++;
        }

        for (int j = 0; j < n; j++) {
            for (int i = 0; i < j; i++) {
                if (h_result[b][i + j * n] != sentinel) {
                    failed++;
                    break;
                }
            }
            if (failed > 0) break;
        }
    }

    for (int b = 0; b < batch_size; b++) {
        free_device_matrix(d_A_batch[b]);
        free_device_matrix(d_C_batch[b]);
        free_pinned_host_matrix(h_result[b]);
    }
    CHECK_ROCBLAS(rocblas_destroy_handle(handle));

    return failed == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    log_test_start("TC-8", "Batched Variants: Batch and strided-batch per-batch isolation");
    print_rocm_info();

    bool verbose = false;
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--verbose") {
            verbose = true;
        }
    }

    log_section("Configuration");
    log_info("Testing batched (array-of-pointers) and strided-batched SYRK modes");
    log_info("Batch sizes: 2, 4");
    log_info("Problem size: n=16");
    log_info("K values: 50, 512");

    std::vector<int> batch_sizes = {2, 4};
    std::vector<int> n_values = {16};
    std::vector<int> k_values = {50, 512};

    int total_tests = 0;
    int passed_tests = 0;

    log_section("Running Tests");

    for (int batch_size : batch_sizes) {
        for (int n : n_values) {
            for (int k : k_values) {
                for (bool is_strided : {false, true}) {
                    std::string batch_mode = is_strided ? "strided" : "batched";
                    std::string case_name = "batch=" + std::to_string(batch_size) +
                                           " n=" + std::to_string(n) +
                                           " k=" + std::to_string(k) +
                                           " mode=" + batch_mode;

                    total_tests++;
                    int result = test_batched_case(n, k, batch_size, is_strided);

                    if (result == 0) {
                        passed_tests++;
                        if (verbose) {
                            printf("  PASS: %s\n", case_name.c_str());
                        }
                    } else {
                        printf("  FAIL: %s\n", case_name.c_str());
                    }
                }
            }
        }
    }

    log_section("Results Summary");
    log_info("Total tests: %d", total_tests);
    log_info("Passed: %d", passed_tests);
    log_info("Failed: %d", total_tests - passed_tests);

    bool overall_passed = (passed_tests == total_tests);
    log_test_end("TC-8", overall_passed);
    return overall_passed ? 0 : 1;
}

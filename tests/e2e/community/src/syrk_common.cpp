// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
syrk_common.cpp -- Shared utilities for rocBLAS SYRK triangle isolation test suite.

Ported from:   https://github.com/AMD-Internal/AIGQA-Tests/tree/main/test_contents/cust_defect_tests/rocblas_syrk_triangle_isolation
Upstream ref:  AIGQA-Tests private source withheld; approval recorded
Ported on:     2026-12-03
OSS license:   MIT
*/

#include "syrk_common.h"
#include <cstdarg>
#include <cstdlib>
#include <iostream>
#include <algorithm>

// GPU detection
GPUInfo get_gpu_info() {
    GPUInfo info;
    info.device_id = 0;

    CHECK_HIP(hipGetDeviceCount(&info.gpu_count));
    CHECK_HIP(hipGetDevice(&info.device_id));

    hipDeviceProp_t prop;
    CHECK_HIP(hipGetDeviceProperties(&prop, info.device_id));
    snprintf(info.arch, sizeof(info.arch), "%s", prop.gcnArchName);

    return info;
}

void print_rocm_info() {
    GPUInfo info = get_gpu_info();
    printf("GPU Info:\n");
    printf("  Device ID: %d\n", info.device_id);
    printf("  GPU Count: %d\n", info.gpu_count);
    printf("  Architecture: %s\n", info.arch);
}

// Memory management
float* allocate_device_matrix(size_t size) {
    float* ptr;
    CHECK_HIP(hipMalloc(&ptr, size * sizeof(float)));
    return ptr;
}

double* allocate_device_matrix_double(size_t size) {
    double* ptr;
    CHECK_HIP(hipMalloc(&ptr, size * sizeof(double)));
    return ptr;
}

void free_device_matrix(void* ptr) {
    if (ptr) {
        CHECK_HIP(hipFree(ptr));
    }
}

float* allocate_pinned_host_matrix(size_t size) {
    float* ptr;
    CHECK_HIP(hipHostMalloc(&ptr, size * sizeof(float)));
    return ptr;
}

double* allocate_pinned_host_matrix_double(size_t size) {
    double* ptr;
    CHECK_HIP(hipHostMalloc(&ptr, size * sizeof(double)));
    return ptr;
}

void free_pinned_host_matrix(void* ptr) {
    if (ptr) {
        CHECK_HIP(hipHostFree(ptr));
    }
}

// Sentinel fill
void fill_sentinel_float(float* d_ptr, size_t size, float sentinel) {
    float* h_data = allocate_pinned_host_matrix(size);
    for (size_t i = 0; i < size; i++) {
        h_data[i] = sentinel;
    }
    CHECK_HIP(hipMemcpy(d_ptr, h_data, size * sizeof(float), hipMemcpyHostToDevice));
    free_pinned_host_matrix(h_data);
}

void fill_sentinel_double(double* d_ptr, size_t size, double sentinel) {
    double* h_data = allocate_pinned_host_matrix_double(size);
    for (size_t i = 0; i < size; i++) {
        h_data[i] = sentinel;
    }
    CHECK_HIP(hipMemcpy(d_ptr, h_data, size * sizeof(double), hipMemcpyHostToDevice));
    free_pinned_host_matrix(h_data);
}

// Sentinel verification
bool verify_sentinel_regions(float* d_matrix, int n, int ld,
                             bool* expected_updated, float sentinel,
                             std::string& error_msg) {
    float* h_matrix = allocate_pinned_host_matrix(ld * n);
    CHECK_HIP(hipMemcpy(h_matrix, d_matrix, ld * n * sizeof(float), hipMemcpyDeviceToHost));

    for (int j = 0; j < n; j++) {
        for (int i = 0; i < ld; i++) {
            int idx = i + j * ld;
            if (idx < n * n) {
                bool should_update = (expected_updated != nullptr) ? expected_updated[idx] : false;
                float val = h_matrix[idx];

                if (!should_update && val != sentinel) {
                    error_msg = "Sentinel value changed at (" + std::to_string(i) + "," + std::to_string(j) +
                               "): expected " + std::to_string(sentinel) + " but got " + std::to_string(val);
                    free_pinned_host_matrix(h_matrix);
                    return false;
                }
            }
        }
    }

    free_pinned_host_matrix(h_matrix);
    return true;
}

bool verify_sentinel_regions_double(double* d_matrix, int n, int ld,
                                    bool* expected_updated, double sentinel,
                                    std::string& error_msg) {
    double* h_matrix = allocate_pinned_host_matrix_double(ld * n);
    CHECK_HIP(hipMemcpy(h_matrix, d_matrix, ld * n * sizeof(double), hipMemcpyDeviceToHost));

    for (int j = 0; j < n; j++) {
        for (int i = 0; i < ld; i++) {
            int idx = i + j * ld;
            if (idx < n * n) {
                bool should_update = (expected_updated != nullptr) ? expected_updated[idx] : false;
                double val = h_matrix[idx];

                if (!should_update && val != sentinel) {
                    error_msg = "Sentinel value changed at (" + std::to_string(i) + "," + std::to_string(j) +
                               "): expected " + std::to_string(sentinel) + " but got " + std::to_string(val);
                    free_pinned_host_matrix(h_matrix);
                    return false;
                }
            }
        }
    }

    free_pinned_host_matrix(h_matrix);
    return true;
}

// Matrix comparison
bool compare_matrices(float* d_result, float* d_reference, int n, int ld,
                      float rtol, float atol, std::string& error_msg) {
    float* h_result = allocate_pinned_host_matrix(ld * n);
    float* h_reference = allocate_pinned_host_matrix(ld * n);

    CHECK_HIP(hipMemcpy(h_result, d_result, ld * n * sizeof(float), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_reference, d_reference, ld * n * sizeof(float), hipMemcpyDeviceToHost));

    bool matches = true;
    float max_error = 0.0f;

    for (int j = 0; j < n; j++) {
        for (int i = 0; i < ld; i++) {
            float res = h_result[i + j * ld];
            float ref = h_reference[i + j * ld];
            float error = fabs(res - ref);
            float tolerance = atol + rtol * fabs(ref);

            if (error > tolerance) {
                matches = false;
                max_error = std::max(max_error, error);
                if (max_error == error) {
                    error_msg = "Mismatch at (" + std::to_string(i) + "," + std::to_string(j) +
                               "): expected " + std::to_string(ref) + " got " + std::to_string(res) +
                               " error " + std::to_string(error);
                }
            }
        }
    }

    free_pinned_host_matrix(h_result);
    free_pinned_host_matrix(h_reference);

    return matches;
}

bool compare_matrices_double(double* d_result, double* d_reference, int n, int ld,
                             double rtol, double atol, std::string& error_msg) {
    double* h_result = allocate_pinned_host_matrix_double(ld * n);
    double* h_reference = allocate_pinned_host_matrix_double(ld * n);

    CHECK_HIP(hipMemcpy(h_result, d_result, ld * n * sizeof(double), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_reference, d_reference, ld * n * sizeof(double), hipMemcpyDeviceToHost));

    bool matches = true;
    double max_error = 0.0;

    for (int j = 0; j < n; j++) {
        for (int i = 0; i < ld; i++) {
            double res = h_result[i + j * ld];
            double ref = h_reference[i + j * ld];
            double error = fabs(res - ref);
            double tolerance = atol + rtol * fabs(ref);

            if (error > tolerance) {
                matches = false;
                max_error = std::max(max_error, error);
                if (max_error == error) {
                    error_msg = "Mismatch at (" + std::to_string(i) + "," + std::to_string(j) +
                               "): expected " + std::to_string(ref) + " got " + std::to_string(res) +
                               " error " + std::to_string(error);
                }
            }
        }
    }

    free_pinned_host_matrix(h_result);
    free_pinned_host_matrix(h_reference);

    return matches;
}

// Random matrix generation
void generate_random_matrix(float* h_matrix, int m, int n, int seed) {
    srand(seed);
    for (int i = 0; i < m * n; i++) {
        h_matrix[i] = (float)rand() / RAND_MAX - 0.5f;
    }
}

void generate_random_matrix_double(double* h_matrix, int m, int n, int seed) {
    srand(seed);
    for (int i = 0; i < m * n; i++) {
        h_matrix[i] = (double)rand() / RAND_MAX - 0.5;
    }
}

// SPD matrix generation
void generate_spd_matrix(float* h_matrix, int n, int seed) {
    float* temp = new float[n * n];
    generate_random_matrix(temp, n, n, seed);

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            h_matrix[i + j * n] = 0.0f;
            for (int k = 0; k < n; k++) {
                h_matrix[i + j * n] += temp[i + k * n] * temp[j + k * n];
            }
        }
    }

    for (int i = 0; i < n; i++) {
        h_matrix[i + i * n] += (float)n;
    }

    delete[] temp;
}

void generate_spd_matrix_double(double* h_matrix, int n, int seed) {
    double* temp = new double[n * n];
    generate_random_matrix_double(temp, n, n, seed);

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            h_matrix[i + j * n] = 0.0;
            for (int k = 0; k < n; k++) {
                h_matrix[i + j * n] += temp[i + k * n] * temp[j + k * n];
            }
        }
    }

    for (int i = 0; i < n; i++) {
        h_matrix[i + i * n] += (double)n;
    }

    delete[] temp;
}

// CPU reference SYRK
void syrk_cpu_reference_float(rocblas_fill uplo, rocblas_operation transA,
                              int n, int k, float alpha, float* h_A, int lda,
                              float beta, float* h_C, int ldc) {
    // Simple CPU implementation
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int p = 0; p < k; p++) {
                float a_ip = (transA == rocblas_operation_none) ? h_A[i + p * lda] : h_A[p + i * lda];
                float a_jp = (transA == rocblas_operation_none) ? h_A[j + p * lda] : h_A[p + j * lda];
                sum += a_ip * a_jp;
            }

            bool update = false;
            if (uplo == rocblas_fill_lower && i >= j) update = true;
            if (uplo == rocblas_fill_upper && i <= j) update = true;

            if (update) {
                h_C[i + j * ldc] = alpha * sum + beta * h_C[i + j * ldc];
            }
        }
    }
}

void syrk_cpu_reference_double(rocblas_fill uplo, rocblas_operation transA,
                               int n, int k, double alpha, double* h_A, int lda,
                               double beta, double* h_C, int ldc) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double sum = 0.0;
            for (int p = 0; p < k; p++) {
                double a_ip = (transA == rocblas_operation_none) ? h_A[i + p * lda] : h_A[p + i * lda];
                double a_jp = (transA == rocblas_operation_none) ? h_A[j + p * lda] : h_A[p + j * lda];
                sum += a_ip * a_jp;
            }

            bool update = false;
            if (uplo == rocblas_fill_lower && i >= j) update = true;
            if (uplo == rocblas_fill_upper && i <= j) update = true;

            if (update) {
                h_C[i + j * ldc] = alpha * sum + beta * h_C[i + j * ldc];
            }
        }
    }
}

// Logging
void log_test_start(const char* test_name, const char* description) {
    printf("\n========================================\n");
    printf("TEST: %s\n", test_name);
    printf("DESC: %s\n", description);
    printf("========================================\n");
}

void log_test_end(const char* test_name, bool passed, const char* reason) {
    printf("\n%s: %s", test_name, passed ? "PASSED" : "FAILED");
    if (reason && !passed) {
        printf(" - %s", reason);
    }
    printf("\n");
}

void log_section(const char* section_name) {
    printf("\n--- %s ---\n", section_name);
}

void log_info(const char* format, ...) {
    va_list args;
    va_start(args, format);
    vprintf(format, args);
    va_end(args);
    printf("\n");
}

void log_error(const char* format, ...) {
    fprintf(stderr, "ERROR: ");
    va_list args;
    va_start(args, format);
    vfprintf(stderr, format, args);
    va_end(args);
    fprintf(stderr, "\n");
}

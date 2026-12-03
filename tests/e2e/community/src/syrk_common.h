// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
syrk_common.h -- Shared utilities for rocBLAS SYRK triangle isolation test suite.

Ported from:   https://github.com/AMD-Internal/AIGQA-Tests/tree/main/test_contents/cust_defect_tests/rocblas_syrk_triangle_isolation
Upstream ref:  AIGQA-Tests private source withheld; approval recorded
Ported on:     2026-12-03
OSS license:   MIT

Provides GPU detection, device memory management, sentinel fill/verification,
matrix comparison, and CPU reference SYRK implementation for testing.
*/

#ifndef SYRK_COMMON_H
#define SYRK_COMMON_H

// HIP compatibility: define __AMDGCN_WAVEFRONT_SIZE if not provided by compiler
#ifndef __AMDGCN_WAVEFRONT_SIZE
#define __AMDGCN_WAVEFRONT_SIZE 64
#endif

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
#include <string>

// GPU detection and info
struct GPUInfo {
    int device_id;
    int gpu_count;
    char arch[256];
};

GPUInfo get_gpu_info();
void print_rocm_info();

// Memory management
float* allocate_device_matrix(size_t size);
double* allocate_device_matrix_double(size_t size);
void free_device_matrix(void* ptr);

float* allocate_pinned_host_matrix(size_t size);
double* allocate_pinned_host_matrix_double(size_t size);
void free_pinned_host_matrix(void* ptr);

// Sentinel fill and verification
void fill_sentinel_float(float* d_ptr, size_t size, float sentinel);
void fill_sentinel_double(double* d_ptr, size_t size, double sentinel);

bool verify_sentinel_regions(float* d_matrix, int n, int ld,
                             bool* expected_updated, float sentinel,
                             std::string& error_msg);

bool verify_sentinel_regions_double(double* d_matrix, int n, int ld,
                                    bool* expected_updated, double sentinel,
                                    std::string& error_msg);

// Matrix comparison with tolerance
bool compare_matrices(float* d_result, float* d_reference, int n, int ld,
                      float rtol, float atol, std::string& error_msg);

bool compare_matrices_double(double* d_result, double* d_reference, int n, int ld,
                             double rtol, double atol, std::string& error_msg);

// Triangle verification
bool verify_triangle(float* d_matrix, int n, int ld, rocblas_fill uplo,
                     std::string& error_msg);

bool verify_triangle_double(double* d_matrix, int n, int ld, rocblas_fill uplo,
                            std::string& error_msg);

// Reference computation
void generate_random_matrix(float* h_matrix, int m, int n, int seed);
void generate_random_matrix_double(double* h_matrix, int m, int n, int seed);

void generate_spd_matrix(float* h_matrix, int n, int seed);
void generate_spd_matrix_double(double* h_matrix, int n, int seed);

// CPU reference SYRK (using CPU BLAS if available, or simple impl)
void syrk_cpu_reference_float(rocblas_fill uplo, rocblas_operation transA,
                              int n, int k, float alpha, float* h_A, int lda,
                              float beta, float* h_C, int ldc);

void syrk_cpu_reference_double(rocblas_fill uplo, rocblas_operation transA,
                               int n, int k, double alpha, double* h_A, int lda,
                               double beta, double* h_C, int ldc);

// Logging utilities
void log_test_start(const char* test_name, const char* description);
void log_test_end(const char* test_name, bool passed, const char* reason = "");
void log_section(const char* section_name);
void log_info(const char* format, ...);
void log_error(const char* format, ...);

// HIP error checking
#define CHECK_HIP(call) \
    do { \
        hipError_t err = call; \
        if (err != hipSuccess) { \
            fprintf(stderr, "HIP Error at %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(err)); \
            exit(1); \
        } \
    } while (0)

// rocBLAS error checking
#define CHECK_ROCBLAS(call) \
    do { \
        rocblas_status status = call; \
        if (status != rocblas_status_success) { \
            fprintf(stderr, "rocBLAS Error at %s:%d: %d\n", __FILE__, __LINE__, status); \
            exit(1); \
        } \
    } while (0)

#endif // SYRK_COMMON_H

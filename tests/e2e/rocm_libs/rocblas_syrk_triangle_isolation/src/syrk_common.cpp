// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
syrk_common.cpp -- Shared utilities for the rocBLAS SYRK triangle isolation suite.
*/

#include "syrk_common.h"

#include <cmath>
#include <cstring>
#include <random>

namespace {

// Allowed error per element, relative to Reference::magnitude.
constexpr double kValueTolerance = 1e-5;
constexpr int kMaxReported = 5;

bool in_triangle(rocblas_fill uplo, int i, int j) {
    return uplo == rocblas_fill_lower ? i >= j : i <= j;
}

bool matches(const Reference& ref, int i, int j, float actual) {
    const size_t idx = i + static_cast<size_t>(j) * ref.n;
    // Written so that NaN counts as a mismatch.
    return std::fabs(actual - ref.value[idx]) <= kValueTolerance * ref.magnitude[idx];
}

}  // namespace

const char* uplo_name(rocblas_fill uplo) {
    return uplo == rocblas_fill_lower ? "lower" : "upper";
}

std::vector<float> random_matrix(size_t size, unsigned seed) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> data(size);
    for (float& x : data) x = dist(gen);
    return data;
}

std::vector<float> canary_matrix(size_t size) {
    std::vector<float> data(size);
    for (size_t i = 0; i < size; i++) data[i] = -100000.0f - static_cast<float>(i);
    return data;
}

Reference syrk_reference(rocblas_operation trans, int n, int k, const float* a, int lda) {
    const size_t elements = static_cast<size_t>(n) * n;
    Reference ref{n, std::vector<double>(elements), std::vector<double>(elements)};
    const bool no_trans = trans == rocblas_operation_none;
    const size_t row_step = no_trans ? 1 : lda;
    const size_t k_step = no_trans ? lda : 1;

    for (int j = 0; j < n; j++) {
        for (int i = j; i < n; i++) {
            double sum = 0.0;
            double magnitude = 0.0;
            for (int p = 0; p < k; p++) {
                const double product = static_cast<double>(a[i * row_step + p * k_step]) * a[j * row_step + p * k_step];
                sum += product;
                magnitude += std::fabs(product);
            }
            const size_t lower = i + static_cast<size_t>(j) * n;
            const size_t upper = j + static_cast<size_t>(i) * n;
            ref.value[lower] = ref.value[upper] = sum;
            ref.magnitude[lower] = ref.magnitude[upper] = magnitude;
        }
    }
    return ref;
}

int count_value_errors(const std::string& label, rocblas_fill uplo, Diagonal diagonal, const Reference& ref,
                       const float* result, int ldc) {
    int errors = 0;
    for (int j = 0; j < ref.n; j++) {
        for (int i = 0; i < ref.n; i++) {
            if (!in_triangle(uplo, i, j) || (i == j && diagonal == Diagonal::exclude)) continue;
            const float actual = result[i + static_cast<size_t>(j) * ldc];
            if (matches(ref, i, j, actual)) continue;
            if (errors++ < kMaxReported) {
                printf("  %s: %s triangle [%d,%d] expected %g, got %g\n", label.c_str(), uplo_name(uplo), i, j,
                       ref.value[i + static_cast<size_t>(j) * ref.n], actual);
            }
        }
    }
    return errors;
}

int count_unselected_changes(const std::string& label, rocblas_fill uplo, int n, const float* before,
                             const float* result, int ldc) {
    int errors = 0;
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < ldc; i++) {
            if (i < n && in_triangle(uplo, i, j)) continue;
            const size_t idx = i + static_cast<size_t>(j) * ldc;
            if (std::memcmp(&before[idx], &result[idx], sizeof(float)) == 0) continue;
            if (errors++ < kMaxReported) {
                printf("  %s: %s SYRK changed unselected element [%d,%d] from %g to %g\n", label.c_str(),
                       uplo_name(uplo), i, j, before[idx], result[idx]);
            }
        }
    }
    return errors;
}

int run_concurrent_triangles(const std::string& label, const Handle& lower, const Handle& upper, unsigned seed_lower,
                             unsigned seed_upper, bool lower_first) {
    const int n = 50;
    const int k = 550;
    const float alpha = 1.0f;
    const float beta = 0.0f;

    const std::vector<float> a_lower = random_matrix(static_cast<size_t>(n) * k, seed_lower);
    const std::vector<float> a_upper = random_matrix(static_cast<size_t>(n) * k, seed_upper);
    const DeviceBuffer<float> d_a_lower(a_lower);
    const DeviceBuffer<float> d_a_upper(a_upper);
    const DeviceBuffer<float> d_c(canary_matrix(static_cast<size_t>(n) * n));

    auto launch_lower = [&] {
        CHECK_ROCBLAS(rocblas_ssyrk(lower.get(), rocblas_fill_lower, rocblas_operation_none, n, k, &alpha,
                                    d_a_lower.get(), n, &beta, d_c.get(), n));
    };
    auto launch_upper = [&] {
        CHECK_ROCBLAS(rocblas_ssyrk(upper.get(), rocblas_fill_upper, rocblas_operation_none, n, k, &alpha,
                                    d_a_upper.get(), n, &beta, d_c.get(), n));
    };
    if (lower_first) {
        launch_lower();
        launch_upper();
    } else {
        launch_upper();
        launch_lower();
    }
    lower.synchronize();
    upper.synchronize();
    const std::vector<float> result = d_c.download();

    const Reference ref_lower = syrk_reference(rocblas_operation_none, n, k, a_lower.data(), n);
    const Reference ref_upper = syrk_reference(rocblas_operation_none, n, k, a_upper.data(), n);
    int errors = count_value_errors(label, rocblas_fill_lower, Diagonal::exclude, ref_lower, result.data(), n);
    errors += count_value_errors(label, rocblas_fill_upper, Diagonal::exclude, ref_upper, result.data(), n);

    // Both operations write the diagonal, so either result is valid there.
    for (int i = 0; i < n; i++) {
        const float actual = result[i + static_cast<size_t>(i) * n];
        if (!matches(ref_lower, i, i, actual) && !matches(ref_upper, i, i, actual)) {
            printf("  %s: diagonal [%d,%d] = %g matches neither operation\n", label.c_str(), i, i, actual);
            errors++;
        }
    }
    return errors;
}

void log_test_start(const char* test_name, const char* description) {
    int device = 0;
    hipDeviceProp_t prop;
    CHECK_HIP(hipGetDevice(&device));
    CHECK_HIP(hipGetDeviceProperties(&prop, device));
    printf("TEST: %s\nDESC: %s\nGPU:  %s\n", test_name, description, prop.gcnArchName);
}

int finish_test(const char* test_name, int errors) {
    if (errors > 0) printf("%d incorrect element(s)\n", errors);
    printf("%s: %s\n", test_name, errors == 0 ? "PASSED" : "FAILED");
    return errors == 0 ? 0 : 1;
}

// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
syrk_common.h -- Shared utilities for the rocBLAS SYRK triangle isolation suite.

Provides RAII device memory and rocBLAS handles, a double-precision CPU
reference, and the two checks every test relies on:
  - the selected triangle matches the reference numerically
  - every element outside the selected triangle is bitwise unchanged
*/

#ifndef SYRK_COMMON_H
#define SYRK_COMMON_H

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#define CHECK_HIP(call) \
    do { \
        hipError_t hip_status_ = (call); \
        if (hip_status_ != hipSuccess) { \
            fprintf(stderr, "HIP Error at %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(hip_status_)); \
            exit(1); \
        } \
    } while (0)

#define CHECK_ROCBLAS(call) \
    do { \
        rocblas_status rocblas_status_ = (call); \
        if (rocblas_status_ != rocblas_status_success) { \
            fprintf(stderr, "rocBLAS Error at %s:%d: %s\n", __FILE__, __LINE__, \
                    rocblas_status_to_string(rocblas_status_)); \
            exit(1); \
        } \
    } while (0)

// Device allocation initialized from, and copied back to, host vectors.
template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(const std::vector<T>& host) : size_(host.size()) {
        CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&ptr_), size_ * sizeof(T)));
        upload(host);
    }
    ~DeviceBuffer() { hipFree(ptr_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() const { return ptr_; }

    void upload(const std::vector<T>& host) {
        CHECK_HIP(hipMemcpy(ptr_, host.data(), size_ * sizeof(T), hipMemcpyHostToDevice));
    }

    std::vector<T> download() const {
        std::vector<T> host(size_);
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipMemcpy(host.data(), ptr_, size_ * sizeof(T), hipMemcpyDeviceToHost));
        return host;
    }

private:
    T* ptr_ = nullptr;
    size_t size_;
};

// rocBLAS handle, optionally bound to its own HIP stream.
class Handle {
public:
    explicit Handle(bool own_stream = false) {
        CHECK_ROCBLAS(rocblas_create_handle(&handle_));
        if (own_stream) {
            CHECK_HIP(hipStreamCreate(&stream_));
            CHECK_ROCBLAS(rocblas_set_stream(handle_, stream_));
        }
    }
    ~Handle() {
        rocblas_destroy_handle(handle_);
        if (stream_) hipStreamDestroy(stream_);
    }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;

    rocblas_handle get() const { return handle_; }
    void synchronize() const { CHECK_HIP(hipStreamSynchronize(stream_)); }

private:
    rocblas_handle handle_ = nullptr;
    hipStream_t stream_ = nullptr;
};

// Double-precision op(A) * op(A)^T, stored as a full n x n matrix.
struct Reference {
    int n;
    std::vector<double> value;
    std::vector<double> magnitude;  // sum of |a_ip * a_jp|, the scale of the rounding error
};

enum class Diagonal { include, exclude };

const char* uplo_name(rocblas_fill uplo);

// Uniform values in [-0.5, 0.5).
std::vector<float> random_matrix(size_t size, unsigned seed);

// Distinct per-element values that SYRK on random_matrix() data does not produce.
std::vector<float> canary_matrix(size_t size);

Reference syrk_reference(rocblas_operation trans, int n, int k, const float* a, int lda);

// Both checks print the first few errors and return the number of bad elements.
int count_value_errors(const std::string& label, rocblas_fill uplo, Diagonal diagonal, const Reference& ref,
                       const float* result, int ldc);
int count_unselected_changes(const std::string& label, rocblas_fill uplo, int n, const float* before,
                             const float* result, int ldc);

// Runs lower and upper SYRK concurrently on one shared matrix; returns the number of bad elements.
int run_concurrent_triangles(const std::string& label, const Handle& lower, const Handle& upper, unsigned seed_lower,
                             unsigned seed_upper, bool lower_first);

void log_test_start(const char* test_name, const char* description);

// Prints the PASSED/FAILED verdict and returns the process exit code.
int finish_test(const char* test_name, int errors);

#endif  // SYRK_COMMON_H

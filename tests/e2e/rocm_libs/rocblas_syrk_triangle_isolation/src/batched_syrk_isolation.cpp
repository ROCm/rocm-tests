// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

/*
batched_syrk_isolation.cpp -- Batched and strided-batched SYRK keep batch items separate.

Each batch item has its own input and reference, so a result written to the
wrong item is a mismatch.
*/

#include "syrk_common.h"

int main() {
    const char* name = "batched_syrk_isolation";
    log_test_start(name, "Batched and strided-batched SYRK, checked per batch item");

    const int n = 16;
    const size_t c_size = static_cast<size_t>(n) * n;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const Handle handle;
    int errors = 0;

    for (int batch : {2, 4}) {
        for (int k : {50, 512}) {
            const size_t a_size = static_cast<size_t>(n) * k;
            const std::vector<float> a = random_matrix(a_size * batch, 50 + k + batch);
            const std::vector<float> before = canary_matrix(c_size * batch);
            const DeviceBuffer<float> d_a(a);

            for (rocblas_fill uplo : {rocblas_fill_lower, rocblas_fill_upper}) {
                for (bool strided : {false, true}) {
                    const DeviceBuffer<float> d_c(before);
                    if (strided) {
                        CHECK_ROCBLAS(rocblas_ssyrk_strided_batched(
                            handle.get(), uplo, rocblas_operation_none, n, k, &alpha, d_a.get(), n,
                            static_cast<rocblas_stride>(a_size), &beta, d_c.get(), n,
                            static_cast<rocblas_stride>(c_size), batch));
                        CHECK_HIP(hipDeviceSynchronize());
                    } else {
                        // The batched API takes device arrays of device pointers.
                        std::vector<float*> a_items(batch);
                        std::vector<float*> c_items(batch);
                        for (int b = 0; b < batch; b++) {
                            a_items[b] = d_a.get() + b * a_size;
                            c_items[b] = d_c.get() + b * c_size;
                        }
                        const DeviceBuffer<float*> d_a_items(a_items);
                        const DeviceBuffer<float*> d_c_items(c_items);
                        CHECK_ROCBLAS(rocblas_ssyrk_batched(handle.get(), uplo, rocblas_operation_none, n, k, &alpha,
                                                            d_a_items.get(), n, &beta, d_c_items.get(), n, batch));
                        CHECK_HIP(hipDeviceSynchronize());
                    }

                    const std::vector<float> result = d_c.download();
                    for (int b = 0; b < batch; b++) {
                        const std::string label = std::string(strided ? "strided" : "batched") +
                                                  " k=" + std::to_string(k) + " item " + std::to_string(b) + "/" +
                                                  std::to_string(batch);
                        const Reference ref = syrk_reference(rocblas_operation_none, n, k, a.data() + b * a_size, n);
                        const float* item = result.data() + b * c_size;
                        errors += count_value_errors(label, uplo, Diagonal::include, ref, item, n);
                        errors += count_unselected_changes(label, uplo, n, before.data() + b * c_size, item, n);
                    }
                }
            }
        }
    }
    return finish_test(name, errors);
}

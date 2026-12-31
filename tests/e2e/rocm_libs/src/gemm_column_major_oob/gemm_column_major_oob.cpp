/*
    Copyright (c) Advanced Micro Devices, Inc., or its affiliates
    SPDX-License-Identifier: MIT

    TEST DESCRIPTION: Native HIP test for gfx1201 Tensile GEMM column-major B out-of-bounds bug.

    Validates that gfx1201 (RDNA4) Tensile GEMM kernel correctly handles column-major B operand
    (transB=T, DTVB1 path) with large K values without computing out-of-bounds device addresses.

    Algorithm selection: run_bf16_gemm() resolves a real algorithm via
    hipblasLtMatmulAlgoGetHeuristic() (with a workspace sized from that heuristic's result)
    instead of passing a null algo/workspace to hipblasLtMatmul(). This exercises hipBLASLt's
    normal production kernel-selection path for these shapes instead of an unspecified fallback,
    and fails loudly (error_out populated, GEMM reported as not-ok) if the library can't return a
    usable algorithm. There is no public, stable API to force the exact MT64x64x64 Tensile tile
    from the original bug report, so tile coverage is still provided indirectly by the
    layout_tile_sweep shapes/K-values rather than by pinning a tile ID.

    Test cases:
    1. exact_repro_column_major_gemm: Reported failing shape (M=608, N=5376, K=21504, bf16, transB=T)
    2. layout_tile_sweep: Sweep transA/transB, K values, and tile shapes on gfx1201
    3. guard_canary_bounds: Canary-based OOB write detection

    Expected output per --subtest:
    - "--subtest exact_repro": Subtest exact_repro_column_major_gemm: PASS/FAIL
    - "--subtest sweep": Subtest layout_tile_sweep[...]: PASS/FAIL per combination, then
      Subtest layout_tile_sweep: PASS/FAIL as the aggregate verdict line
    - "--subtest canary": Subtest guard_canary_bounds: PASS/FAIL
    - "--subtest all": All three subtests

    Each subtest is meant to be invoked as its own OS process (one `--subtest <name>` run per
    subtest), so a GPU page fault in one subtest does not prevent the others from reporting.
*/

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>

// Constants for test configuration.
const int EXACT_REPRO_M = 608;
const int EXACT_REPRO_N = 5376;
const int EXACT_REPRO_K = 21504;

const int SWEEP_M = 256;
const int SWEEP_N = 256;

const int CANARY_SIZE_BYTES = 256;
const uint32_t CANARY_PATTERN = 0xDEADBEEF;
const int CANARY_ELEMENTS = CANARY_SIZE_BYTES / sizeof(uint32_t);

// bf16 is represented as its raw 16-bit storage (truncated/rounded upper half of an fp32 word).
// This avoids depending on a specific ROCm bf16 header/type name while still exercising the
// reported bf16 data path (the OOB bug is dtype-specific; fp16 would not reproduce it).
using bf16_t = uint16_t;

bf16_t float_to_bf16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t rounded = bits + 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<bf16_t>(rounded >> 16);
}

float bf16_to_float(bf16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

void fill_random_bf16(bf16_t* buf, int n) {
    for (int i = 0; i < n; i++) {
        buf[i] = float_to_bf16((rand() % 1000) / 5000.0f - 0.1f);
    }
}

// Utility: Check for finite values in output buffer (no NaN/Inf).
bool check_output_finite(const bf16_t* output, int size) {
    for (int i = 0; i < size; i++) {
        float val = bf16_to_float(output[i]);
        if (!std::isfinite(val)) {
            std::cerr << "Output value " << i << " is non-finite: " << val << std::endl;
            return false;
        }
    }
    return true;
}

// Utility: Check canary regions for corruption.
bool check_canary(const uint32_t* canary, const std::string& region_name) {
    for (int i = 0; i < CANARY_ELEMENTS; i++) {
        if (canary[i] != CANARY_PATTERN) {
            std::cerr << "Canary corruption in " << region_name
                      << " at element " << i
                      << ": expected " << std::hex << CANARY_PATTERN
                      << ", got " << canary[i] << std::dec << std::endl;
            return false;
        }
    }
    return true;
}

// Utility: hipMemcpy wrapper that reports failure instead of letting it pass silently. A silent
// copy failure here would leave host buffers holding their pre-copy contents (often a memset-0
// buffer), which check_output_finite() would wrongly accept as valid, finite output.
bool checked_memcpy(void* dst, const void* src, size_t count, hipMemcpyKind kind, const char* what) {
    hipError_t err = hipMemcpy(dst, src, count, kind);
    if (err != hipSuccess) {
        std::cerr << "hipMemcpy failed (" << what << "): " << hipGetErrorString(err) << std::endl;
        return false;
    }
    return true;
}

// Shared GEMM runner used by all three subtests: C = alpha * op(A) * op(B) + beta * C, bf16 in / fp32 compute.
// A/B buffers are always M*K / K*N elements; the physical (rows, cols, ld) passed to hipBLASLt
// are derived below from transA/transB so op(A) is always (M,K) and op(B) is always (K,N) --
// transA/transB select the reported column-major-B repro (transB=T) or any other combination
// exercised by the sweep.
bool run_bf16_gemm(int M, int N, int K,
                    hipblasOperation_t transA, hipblasOperation_t transB,
                    bf16_t* d_A, bf16_t* d_B, bf16_t* d_C,
                    std::string* error_out = nullptr) {
    hipblasLtHandle_t handle = nullptr;
    if (hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS) {
        if (error_out) *error_out = "hipblasLtCreate failed";
        return false;
    }

    // hipBLASLt matrix layouts are column-major: (rows, cols, ld) must describe the buffer's
    // actual physical storage, and transA/transB tell the library to transpose that stored
    // matrix into the operand shape the GEMM needs. The A/B buffers are always allocated with
    // M*K / K*N elements regardless of transA/transB, so the physical (rows, cols) must swap
    // with the requested transpose: using a fixed (M,K)/(K,N) declaration regardless of transB
    // both (a) gives op(B) the wrong dimensions for the multiply when transB=T (mismatching the
    // reported column-major-B layout) and (b) sets ld to a value that does not bound
    // the buffer's real footprint, which the library can then read/write past.
    int64_t a_rows = (transA == HIPBLAS_OP_N) ? M : K;
    int64_t a_cols = (transA == HIPBLAS_OP_N) ? K : M;
    int64_t b_rows = (transB == HIPBLAS_OP_N) ? K : N;
    int64_t b_cols = (transB == HIPBLAS_OP_N) ? N : K;

    hipblasLtMatrixLayout_t matA = nullptr;
    hipblasLtMatrixLayout_t matB = nullptr;
    hipblasLtMatrixLayout_t matC = nullptr;
    hipblasLtMatrixLayoutCreate(&matA, HIPBLAS_R_16B, a_rows, a_cols, a_rows);
    hipblasLtMatrixLayoutCreate(&matB, HIPBLAS_R_16B, b_rows, b_cols, b_rows);
    hipblasLtMatrixLayoutCreate(&matC, HIPBLAS_R_16B, M, N, M);

    hipblasLtMatmulDesc_t matmul = nullptr;
    hipblasLtMatmulDescCreate(&matmul, HIPBLAS_COMPUTE_32F, HIPBLAS_R_32F);
    hipblasLtMatmulDescSetAttribute(matmul, HIPBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    hipblasLtMatmulDescSetAttribute(matmul, HIPBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));

    float alpha = 1.0f;
    float beta = 0.0f;

    // Resolve a real algorithm via the heuristic API rather than passing a null algo/workspace:
    // this routes through hipBLASLt's normal kernel-selection path for these shapes instead of an
    // unspecified fallback.
    hipblasLtMatmulPreference_t pref = nullptr;
    hipblasLtMatmulPreferenceCreate(&pref);
    size_t max_workspace_bytes = 32ull * 1024 * 1024;
    hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_workspace_bytes, sizeof(max_workspace_bytes));

    hipblasLtMatmulHeuristicResult_t heuristic_result = {};
    int returned_count = 0;
    hipblasStatus_t heuristic_status = hipblasLtMatmulAlgoGetHeuristic(
        handle, matmul, matA, matB, matC, matC, pref, 1, &heuristic_result, &returned_count);
    hipblasLtMatmulPreferenceDestroy(pref);

    bool ok = false;
    if (heuristic_status != HIPBLAS_STATUS_SUCCESS || returned_count == 0) {
        if (error_out) {
            *error_out = "hipblasLtMatmulAlgoGetHeuristic returned no usable algorithm (status " +
                         std::to_string(static_cast<int>(heuristic_status)) + ")";
        }
    } else {
        void* d_workspace = nullptr;
        size_t workspace_bytes = heuristic_result.workspaceSize;
        bool workspace_ok = true;
        if (workspace_bytes > 0 && hipMalloc(&d_workspace, workspace_bytes) != hipSuccess) {
            if (error_out) *error_out = "Failed to allocate hipBLASLt workspace";
            workspace_ok = false;
        }

        if (workspace_ok) {
            hipblasStatus_t status = hipblasLtMatmul(
                handle, matmul,
                &alpha, d_A, matA, d_B, matB,
                &beta, d_C, matC, d_C, matC,
                &heuristic_result.algo, d_workspace, workspace_bytes, 0);

            ok = (status == HIPBLAS_STATUS_SUCCESS);
            if (ok) {
                hipError_t hip_error = hipDeviceSynchronize();
                if (hip_error != hipSuccess) {
                    ok = false;
                    if (error_out) *error_out = std::string("hipDeviceSynchronize failed: ") + hipGetErrorString(hip_error);
                }
            } else if (error_out) {
                *error_out = "hipblasLtMatmul failed with status " + std::to_string(static_cast<int>(status));
            }
        }

        hipFree(d_workspace);
    }

    hipblasLtMatmulDescDestroy(matmul);
    hipblasLtMatrixLayoutDestroy(matA);
    hipblasLtMatrixLayoutDestroy(matB);
    hipblasLtMatrixLayoutDestroy(matC);
    hipblasLtDestroy(handle);

    return ok;
}

// Test Case 1: Exact reproduction of the reported shape (M=608, N=5376, K=21504, bf16, transB=T).
bool test_exact_repro_column_major_gemm() {
    std::cout << "Running exact_repro_column_major_gemm..." << std::endl;

    int size_A = EXACT_REPRO_M * EXACT_REPRO_K;
    int size_B = EXACT_REPRO_K * EXACT_REPRO_N;
    int size_C = EXACT_REPRO_M * EXACT_REPRO_N;

    bf16_t* h_A = new bf16_t[size_A];
    bf16_t* h_B = new bf16_t[size_B];
    bf16_t* h_C = new bf16_t[size_C];

    fill_random_bf16(h_A, size_A);
    fill_random_bf16(h_B, size_B);
    memset(h_C, 0, size_C * sizeof(bf16_t));

    bf16_t* d_A = nullptr;
    bf16_t* d_B = nullptr;
    bf16_t* d_C = nullptr;

    if (hipMalloc(&d_A, size_A * sizeof(bf16_t)) != hipSuccess ||
        hipMalloc(&d_B, size_B * sizeof(bf16_t)) != hipSuccess ||
        hipMalloc(&d_C, size_C * sizeof(bf16_t)) != hipSuccess) {
        std::cerr << "Failed to allocate device memory." << std::endl;
        hipFree(d_A);
        hipFree(d_B);
        hipFree(d_C);
        delete[] h_A;
        delete[] h_B;
        delete[] h_C;
        return false;
    }

    bool copies_ok =
        checked_memcpy(d_A, h_A, size_A * sizeof(bf16_t), hipMemcpyHostToDevice, "A host->device") &&
        checked_memcpy(d_B, h_B, size_B * sizeof(bf16_t), hipMemcpyHostToDevice, "B host->device") &&
        checked_memcpy(d_C, h_C, size_C * sizeof(bf16_t), hipMemcpyHostToDevice, "C host->device");

    std::string err;
    bool gemm_ok = copies_ok && run_bf16_gemm(EXACT_REPRO_M, EXACT_REPRO_N, EXACT_REPRO_K,
                                  HIPBLAS_OP_N, HIPBLAS_OP_T,
                                  d_A, d_B, d_C, &err);

    bool output_valid = false;
    if (gemm_ok) {
        bool copy_back_ok = checked_memcpy(h_C, d_C, size_C * sizeof(bf16_t), hipMemcpyDeviceToHost, "C device->host");
        output_valid = copy_back_ok && check_output_finite(h_C, size_C);
    } else if (!copies_ok) {
        std::cerr << "Failed to copy input buffers to device for exact_repro_column_major_gemm." << std::endl;
    } else {
        std::cerr << err << std::endl;
    }

    hipFree(d_A);
    hipFree(d_B);
    hipFree(d_C);
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;

    return gemm_ok && output_valid;
}

// Test Case 2: Sweep transA/transB combinations and K values, actually invoking the GEMM
// for every combination (the previous version never issued a GEMM and always passed trivially).
bool test_layout_tile_sweep() {
    std::cout << "Running layout_tile_sweep..." << std::endl;

    int transA_choices[] = {0, 1}; // 0 = N, 1 = T
    int transB_choices[] = {0, 1};
    int K_values[] = {64, 4096, 21504, 21568};

    int pass_count = 0;
    int fail_count = 0;

    for (int transA : transA_choices) {
        for (int transB : transB_choices) {
            for (int K : K_values) {
                char trans_label[128];
                snprintf(trans_label, sizeof(trans_label), "transA=%s,transB=%s,K=%d",
                         transA ? "T" : "N", transB ? "T" : "N", K);

                int size_A = SWEEP_M * K;
                int size_B = K * SWEEP_N;
                int size_C = SWEEP_M * SWEEP_N;

                bf16_t* h_A = new bf16_t[size_A];
                bf16_t* h_B = new bf16_t[size_B];
                bf16_t* h_C = new bf16_t[size_C];

                fill_random_bf16(h_A, size_A);
                fill_random_bf16(h_B, size_B);
                memset(h_C, 0, size_C * sizeof(bf16_t));

                bf16_t* d_A = nullptr;
                bf16_t* d_B = nullptr;
                bf16_t* d_C = nullptr;

                if (hipMalloc(&d_A, size_A * sizeof(bf16_t)) != hipSuccess ||
                    hipMalloc(&d_B, size_B * sizeof(bf16_t)) != hipSuccess ||
                    hipMalloc(&d_C, size_C * sizeof(bf16_t)) != hipSuccess) {
                    std::cerr << "Failed to allocate device memory for sweep." << std::endl;
                    hipFree(d_A);
                    hipFree(d_B);
                    hipFree(d_C);
                    delete[] h_A;
                    delete[] h_B;
                    delete[] h_C;
                    fail_count++;
                    continue;
                }

                bool copies_ok =
                    checked_memcpy(d_A, h_A, size_A * sizeof(bf16_t), hipMemcpyHostToDevice, "sweep A host->device") &&
                    checked_memcpy(d_B, h_B, size_B * sizeof(bf16_t), hipMemcpyHostToDevice, "sweep B host->device") &&
                    checked_memcpy(d_C, h_C, size_C * sizeof(bf16_t), hipMemcpyHostToDevice, "sweep C host->device");

                std::string err;
                hipblasOperation_t opA = transA ? HIPBLAS_OP_T : HIPBLAS_OP_N;
                hipblasOperation_t opB = transB ? HIPBLAS_OP_T : HIPBLAS_OP_N;
                bool gemm_ok = copies_ok && run_bf16_gemm(SWEEP_M, SWEEP_N, K, opA, opB, d_A, d_B, d_C, &err);

                bool sweep_pass = false;
                if (gemm_ok) {
                    bool copy_back_ok = checked_memcpy(h_C, d_C, size_C * sizeof(bf16_t), hipMemcpyDeviceToHost, "sweep C device->host");
                    sweep_pass = copy_back_ok && check_output_finite(h_C, size_C);
                } else if (!copies_ok) {
                    std::cerr << "[" << trans_label << "] Failed to copy input buffers to device" << std::endl;
                } else {
                    std::cerr << "[" << trans_label << "] " << err << std::endl;
                }

                if (sweep_pass) {
                    std::cout << "Subtest layout_tile_sweep[" << trans_label << "]: PASS" << std::endl;
                    pass_count++;
                } else {
                    std::cout << "Subtest layout_tile_sweep[" << trans_label << "]: FAIL" << std::endl;
                    fail_count++;
                }

                hipFree(d_A);
                hipFree(d_B);
                hipFree(d_C);
                delete[] h_A;
                delete[] h_B;
                delete[] h_C;
            }
        }
    }

    std::cout << "layout_tile_sweep summary: " << pass_count << " PASS, " << fail_count << " FAIL" << std::endl;
    return fail_count == 0;
}

// Test Case 3: Guard canary bounds check. Allocates each device buffer with a 256-byte
// canary region immediately before and after the actual GEMM operand, so a kernel that
// writes outside the operand it was given corrupts an adjacent, checkable region instead
// of silently landing in unrelated device memory.
bool test_guard_canary_bounds() {
    std::cout << "Running guard_canary_bounds..." << std::endl;

    const int M = EXACT_REPRO_M;
    const int N = EXACT_REPRO_N;
    const int K = EXACT_REPRO_K;

    int size_A = M * K;
    int size_B = K * N;
    int size_C = M * N;

    size_t guard_bytes = static_cast<size_t>(CANARY_SIZE_BYTES);
    size_t bytes_A = size_A * sizeof(bf16_t);
    size_t bytes_B = size_B * sizeof(bf16_t);
    size_t bytes_C = size_C * sizeof(bf16_t);
    size_t total_A = guard_bytes + bytes_A + guard_bytes;
    size_t total_B = guard_bytes + bytes_B + guard_bytes;
    size_t total_C = guard_bytes + bytes_C + guard_bytes;

    bf16_t* h_A = new bf16_t[size_A];
    bf16_t* h_B = new bf16_t[size_B];
    bf16_t* h_C = new bf16_t[size_C];
    fill_random_bf16(h_A, size_A);
    fill_random_bf16(h_B, size_B);
    memset(h_C, 0, bytes_C);

    uint32_t guard_pattern[CANARY_ELEMENTS];
    for (int i = 0; i < CANARY_ELEMENTS; i++) {
        guard_pattern[i] = CANARY_PATTERN;
    }

    uint8_t* d_A_raw = nullptr;
    uint8_t* d_B_raw = nullptr;
    uint8_t* d_C_raw = nullptr;

    if (hipMalloc(&d_A_raw, total_A) != hipSuccess ||
        hipMalloc(&d_B_raw, total_B) != hipSuccess ||
        hipMalloc(&d_C_raw, total_C) != hipSuccess) {
        std::cerr << "Failed to allocate device memory for canary test." << std::endl;
        hipFree(d_A_raw);
        hipFree(d_B_raw);
        hipFree(d_C_raw);
        delete[] h_A;
        delete[] h_B;
        delete[] h_C;
        return false;
    }

    // Lay down guard regions on the device, then the real operand payload in between.
    bool guards_ok =
        checked_memcpy(d_A_raw, guard_pattern, guard_bytes, hipMemcpyHostToDevice, "A_prefix guard") &&
        checked_memcpy(d_A_raw + guard_bytes + bytes_A, guard_pattern, guard_bytes, hipMemcpyHostToDevice, "A_suffix guard") &&
        checked_memcpy(d_B_raw, guard_pattern, guard_bytes, hipMemcpyHostToDevice, "B_prefix guard") &&
        checked_memcpy(d_B_raw + guard_bytes + bytes_B, guard_pattern, guard_bytes, hipMemcpyHostToDevice, "B_suffix guard") &&
        checked_memcpy(d_C_raw, guard_pattern, guard_bytes, hipMemcpyHostToDevice, "C_prefix guard") &&
        checked_memcpy(d_C_raw + guard_bytes + bytes_C, guard_pattern, guard_bytes, hipMemcpyHostToDevice, "C_suffix guard");

    bf16_t* d_A = reinterpret_cast<bf16_t*>(d_A_raw + guard_bytes);
    bf16_t* d_B = reinterpret_cast<bf16_t*>(d_B_raw + guard_bytes);
    bf16_t* d_C = reinterpret_cast<bf16_t*>(d_C_raw + guard_bytes);

    bool payloads_ok = guards_ok &&
        checked_memcpy(d_A, h_A, bytes_A, hipMemcpyHostToDevice, "A payload") &&
        checked_memcpy(d_B, h_B, bytes_B, hipMemcpyHostToDevice, "B payload") &&
        checked_memcpy(d_C, h_C, bytes_C, hipMemcpyHostToDevice, "C payload");

    std::string err;
    bool gemm_ok = payloads_ok && run_bf16_gemm(M, N, K, HIPBLAS_OP_N, HIPBLAS_OP_T, d_A, d_B, d_C, &err);
    if (!payloads_ok) {
        std::cerr << "Failed to stage canary/payload buffers on device for guard_canary_bounds." << std::endl;
    } else if (!gemm_ok) {
        std::cerr << err << std::endl;
    }

    uint8_t* h_A_full = new uint8_t[total_A];
    uint8_t* h_B_full = new uint8_t[total_B];
    uint8_t* h_C_full = new uint8_t[total_C];
    bool readback_ok =
        checked_memcpy(h_A_full, d_A_raw, total_A, hipMemcpyDeviceToHost, "A readback") &&
        checked_memcpy(h_B_full, d_B_raw, total_B, hipMemcpyDeviceToHost, "B readback") &&
        checked_memcpy(h_C_full, d_C_raw, total_C, hipMemcpyDeviceToHost, "C readback");

    bool test_pass = false;
    if (readback_ok) {
        bool canary_A_prefix = check_canary(reinterpret_cast<uint32_t*>(h_A_full), "A_prefix");
        bool canary_A_suffix = check_canary(reinterpret_cast<uint32_t*>(h_A_full + guard_bytes + bytes_A), "A_suffix");
        bool canary_B_prefix = check_canary(reinterpret_cast<uint32_t*>(h_B_full), "B_prefix");
        bool canary_B_suffix = check_canary(reinterpret_cast<uint32_t*>(h_B_full + guard_bytes + bytes_B), "B_suffix");
        bool canary_C_prefix = check_canary(reinterpret_cast<uint32_t*>(h_C_full), "C_prefix");
        bool canary_C_suffix = check_canary(reinterpret_cast<uint32_t*>(h_C_full + guard_bytes + bytes_C), "C_suffix");
        bool output_valid = gemm_ok &&
            check_output_finite(reinterpret_cast<bf16_t*>(h_C_full + guard_bytes), size_C);

        test_pass = canary_A_prefix && canary_A_suffix &&
                    canary_B_prefix && canary_B_suffix &&
                    canary_C_prefix && canary_C_suffix &&
                    output_valid;
    } else {
        std::cerr << "Failed to read back canary/output buffers for guard_canary_bounds." << std::endl;
    }

    hipFree(d_A_raw);
    hipFree(d_B_raw);
    hipFree(d_C_raw);
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    delete[] h_A_full;
    delete[] h_B_full;
    delete[] h_C_full;

    return test_pass;
}

// Main entry point.
int main(int argc, char** argv) {
    // Parse --subtest argument.
    std::string subtest_arg = "all";
    if (argc > 1 && std::string(argv[1]) == "--subtest" && argc > 2) {
        subtest_arg = argv[2];
    }

    // Run requested subtests.
    bool all_pass = true;

    if (subtest_arg == "exact_repro" || subtest_arg == "all") {
        if (test_exact_repro_column_major_gemm()) {
            std::cout << "Subtest exact_repro_column_major_gemm: PASS" << std::endl;
        } else {
            std::cout << "Subtest exact_repro_column_major_gemm: FAIL" << std::endl;
            all_pass = false;
        }
    }

    if (subtest_arg == "sweep" || subtest_arg == "all") {
        if (test_layout_tile_sweep()) {
            std::cout << "Subtest layout_tile_sweep: PASS" << std::endl;
        } else {
            std::cout << "Subtest layout_tile_sweep: FAIL" << std::endl;
            all_pass = false;
        }
    }

    if (subtest_arg == "canary" || subtest_arg == "all") {
        if (test_guard_canary_bounds()) {
            std::cout << "Subtest guard_canary_bounds: PASS" << std::endl;
        } else {
            std::cout << "Subtest guard_canary_bounds: FAIL" << std::endl;
            all_pass = false;
        }
    }

    return all_pass ? 0 : 1;
}

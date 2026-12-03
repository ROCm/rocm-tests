/*
Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/


// Exit codes: 0 = all PASS (or SKIP), 1 = at least one FAIL, 2 = HIP error.

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Place four signed int8 values into one int32, preserving two's-complement
// bit pattern of each byte lane.
static constexpr int32_t pack4(int a, int b, int c, int d) noexcept {
    const uint32_t ua = static_cast<uint32_t>(a) & 0xFFu;
    const uint32_t ub = static_cast<uint32_t>(b) & 0xFFu;
    const uint32_t uc = static_cast<uint32_t>(c) & 0xFFu;
    const uint32_t ud = static_cast<uint32_t>(d) & 0xFFu;
    return static_cast<int32_t>(ua | (ub << 8) | (uc << 16) | (ud << 24));
}

// ===========================================================================
// TC-01 — Customer Reproducer
//
// q=[1,-1,1,-1], k=[1,1,1,1]  → signed result 0, unsigned (broken) result 512
// ===========================================================================
__global__ void tc01_customer_reproducer(int q, int k, int* out) {
    int result, zero = 0;
    asm volatile("v_dot4_i32_i8 %0, %1, %2, %3"
        : "=v"(result)
        : "v"(q), "v"(k), "v"(zero));
    out[0] = result;
}

// ===========================================================================
// TC-02 — Signed INT8 Edge-Value Matrix (10 boundary vectors, N threads)
// ===========================================================================
__global__ void tc02_edge_value_matrix(const int* q_arr, const int* k_arr,
                                       int* out, int n) {
    int tid = threadIdx.x;
    if (tid >= n) return;
    int result, zero = 0;
    asm volatile("v_dot4_i32_i8 %0, %1, %2, %3"
        : "=v"(result)
        : "v"(q_arr[tid]), "v"(k_arr[tid]), "v"(zero));
    out[tid] = result;
}

// ===========================================================================
// TC-03 — Compiler-Generated vs Inline Assembly Parity
//
// Kernel A: standard C signed int8 arithmetic (compiler-lowered path).
// Kernel B: inline asm v_dot4_i32_i8 (assembler alias path).
// Both must produce bit-identical results.
// ===========================================================================
__global__ void tc03_compiler_path(int q_packed, int k_packed, int* out) {
    const uint32_t q = static_cast<uint32_t>(q_packed);
    const uint32_t k = static_cast<uint32_t>(k_packed);
    const int8_t q0 = static_cast<int8_t>((q >>  0) & 0xFFu), k0 = static_cast<int8_t>((k >>  0) & 0xFFu);
    const int8_t q1 = static_cast<int8_t>((q >>  8) & 0xFFu), k1 = static_cast<int8_t>((k >>  8) & 0xFFu);
    const int8_t q2 = static_cast<int8_t>((q >> 16) & 0xFFu), k2 = static_cast<int8_t>((k >> 16) & 0xFFu);
    const int8_t q3 = static_cast<int8_t>((q >> 24) & 0xFFu), k3 = static_cast<int8_t>((k >> 24) & 0xFFu);
    out[0] = (int)q0*k0 + (int)q1*k1 + (int)q2*k2 + (int)q3*k3;
}

__global__ void tc03_inline_asm_path(int q_packed, int k_packed, int* out) {
    int result, zero = 0;
    asm volatile("v_dot4_i32_i8 %0, %1, %2, %3"
        : "=v"(result)
        : "v"(q_packed), "v"(k_packed), "v"(zero));
    out[0] = result;
}

// ===========================================================================
// TC-04 — Alias vs Explicit Instruction Equivalence
//
// Kernel A: v_dot4_i32_i8 alias (previously broken — no neg_lo set).
// Kernel B: v_dot4_i32_iu8 neg_lo:[1,1,0] explicit form (ground truth).
// Both must return the same signed result.
// ===========================================================================
__global__ void tc04_alias_form(int q, int k, int* out) {
    int result, zero = 0;
    asm volatile("v_dot4_i32_i8 %0, %1, %2, %3"
        : "=v"(result)
        : "v"(q), "v"(k), "v"(zero));
    out[0] = result;
}

__global__ void tc04_explicit_form(int q, int k, int* out) {
    int result, zero = 0;
    asm volatile("v_dot4_i32_iu8 %0, %1, %2, %3 neg_lo:[1,1,0]"
        : "=v"(result)
        : "v"(q), "v"(k), "v"(zero));
    out[0] = result;
}

// ===========================================================================
// TC-05 — Non-Zero Accumulator (src2) Interaction
//
// Validates that the accumulator (src2) correctly participates in the fused
// multiply-add when the dot product involves negative int8 values.
// ===========================================================================
__global__ void tc05_nonzero_accumulator(int q, int k, int acc, int* out) {
    int result;
    asm volatile("v_dot4_i32_i8 %0, %1, %2, %3"
        : "=v"(result)
        : "v"(q), "v"(k), "v"(acc));
    out[0] = result;
}

// ===========================================================================
// Test harness
// ===========================================================================

#define HIP_CHECK(call) do {                                            \
    hipError_t _e = (call);                                             \
    if (_e != hipSuccess) {                                             \
        fprintf(stderr, "HIP error %s:%d — %s: %s\n",                  \
                __FILE__, __LINE__, #call, hipGetErrorString(_e));      \
        std::exit(2);                                                   \
    }                                                                   \
} while (0)

static int  s_pass = 0, s_fail = 0, s_skip = 0;
static char s_msg[256];

static void tc_pass(const char* name) {
    printf("  %-54s PASS\n", name);
    ++s_pass;
}
static void tc_fail(const char* name, const char* detail) {
    printf("  %-54s FAIL  %s\n", name, detail);
    ++s_fail;
}
static void tc_skip(const char* name, const char* reason) {
    printf("  %-54s SKIP  %s\n", name, reason);
    ++s_skip;
}

// Shared edge-value matrix used by TC-02, TC-03, TC-04 (10 vectors).
static constexpr int N_EDGE = 10;
static constexpr int Q_EDGE[N_EDGE] = {
    pack4(1,-1,1,-1),    pack4(-1,-1,-1,-1),       pack4(-128,1,1,1),
    pack4(127,-128,1,-1), pack4(-1,0,-1,0),         pack4(-128,-128,-128,-128),
    pack4(127,127,127,127), pack4(-1,-1,-1,-1),     pack4(-128,0,0,0),
    pack4(1,-1,0,0)
};
static constexpr int K_EDGE[N_EDGE] = {
    pack4(1,1,1,1),    pack4(1,1,1,1),    pack4(1,1,1,1),
    pack4(1,1,1,1),    pack4(1,1,1,1),    pack4(1,1,1,1),
    pack4(1,1,1,1),    pack4(-1,-1,-1,-1), pack4(-1,0,0,0),
    pack4(-1,1,0,0)
};
static constexpr int EXP_EDGE[N_EDGE] = { 0, -4, -125, -1, -2, -512, 508, 4, 128, -2 };

static void run_tc01(int* d_out) {
    int h = 0;
    tc01_customer_reproducer<<<1, 1>>>(pack4(1,-1,1,-1), pack4(1,1,1,1), d_out);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(&h, d_out, sizeof(int), hipMemcpyDeviceToHost));
    if (h == 0)
        tc_pass("TC-01  customer reproducer");
    else {
        snprintf(s_msg, sizeof(s_msg),
                 "expected 0 (signed), got %d (512=unsigned regression)", h);
        tc_fail("TC-01  customer reproducer", s_msg);
    }
}

static void run_tc02(void) {
    int *d_q, *d_k, *d_res;
    int h[N_EDGE] = {};
    HIP_CHECK(hipMalloc(&d_q,   N_EDGE * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_k,   N_EDGE * sizeof(int)));
    HIP_CHECK(hipMalloc(&d_res, N_EDGE * sizeof(int)));
    HIP_CHECK(hipMemcpy(d_q, Q_EDGE, N_EDGE*sizeof(int), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_k, K_EDGE, N_EDGE*sizeof(int), hipMemcpyHostToDevice));
    tc02_edge_value_matrix<<<1, N_EDGE>>>(d_q, d_k, d_res, N_EDGE);
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(h, d_res, N_EDGE*sizeof(int), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_q)); HIP_CHECK(hipFree(d_k)); HIP_CHECK(hipFree(d_res));

    bool ok = true;
    for (int i = 0; i < N_EDGE && ok; ++i) {
        if (h[i] != EXP_EDGE[i]) {
            snprintf(s_msg, sizeof(s_msg),
                     "vector %d: expected %d, got %d", i+1, EXP_EDGE[i], h[i]);
            tc_fail("TC-02  signed INT8 edge-value matrix", s_msg);
            ok = false;
        }
    }
    if (ok) tc_pass("TC-02  signed INT8 edge-value matrix");
}

static void run_tc03(int* d_out) {
    bool ok = true;
    for (int i = 0; i < N_EDGE && ok; ++i) {
        int cmp = 0, asmv = 0;
        tc03_compiler_path  <<<1,1>>>(Q_EDGE[i], K_EDGE[i], d_out);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(&cmp, d_out, sizeof(int), hipMemcpyDeviceToHost));
        tc03_inline_asm_path<<<1,1>>>(Q_EDGE[i], K_EDGE[i], d_out);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(&asmv, d_out, sizeof(int), hipMemcpyDeviceToHost));
        if (cmp != asmv) {
            snprintf(s_msg, sizeof(s_msg),
                     "vector %d: compiler=%d inline_asm=%d", i+1, cmp, asmv);
            tc_fail("TC-03  compiler vs inline asm parity", s_msg);
            ok = false;
        }
    }
    if (ok) tc_pass("TC-03  compiler vs inline asm parity");
}

static void run_tc04(int* d_out) {
    bool ok = true;
    for (int i = 0; i < N_EDGE && ok; ++i) {
        int al = 0, ex = 0;
        tc04_alias_form   <<<1,1>>>(Q_EDGE[i], K_EDGE[i], d_out);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(&al, d_out, sizeof(int), hipMemcpyDeviceToHost));
        tc04_explicit_form<<<1,1>>>(Q_EDGE[i], K_EDGE[i], d_out);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(&ex, d_out, sizeof(int), hipMemcpyDeviceToHost));
        if (al != ex) {
            snprintf(s_msg, sizeof(s_msg),
                     "vector %d: alias=%d explicit=%d (neg_lo missing?)", i+1, al, ex);
            tc_fail("TC-04  alias vs explicit instruction", s_msg);
            ok = false;
        }
    }
    if (ok) tc_pass("TC-04  alias vs explicit instruction");
}

static void run_tc05(int* d_out) {
    constexpr int M = 4;
    constexpr int Q5[M]   = { pack4(1,-1,1,-1), pack4(-1,-1,-1,-1), pack4(-128,0,0,0), pack4(1,1,1,1) };
    constexpr int K5[M]   = { pack4(1,1,1,1),   pack4(1,1,1,1),    pack4(1,0,0,0),    pack4(1,1,1,1) };
    constexpr int ACC5[M] = { 10,  -10,  100,  -100 };
    constexpr int EXP5[M] = { 10,  -14,  -28,   -96 };

    bool ok = true;
    for (int i = 0; i < M && ok; ++i) {
        int h = 0;
        tc05_nonzero_accumulator<<<1,1>>>(Q5[i], K5[i], ACC5[i], d_out);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(&h, d_out, sizeof(int), hipMemcpyDeviceToHost));
        if (h != EXP5[i]) {
            snprintf(s_msg, sizeof(s_msg),
                     "vector %d: expected %d, got %d", i+1, EXP5[i], h);
            tc_fail("TC-05  non-zero accumulator interaction", s_msg);
            ok = false;
        }
    }
    if (ok) tc_pass("TC-05  non-zero accumulator interaction");
}

int main(int argc, char* argv[]) {
    printf("=== v_dot4_i32_i8_signed_semantics (AISQA-9133) ===\n");

    // Optional argument: tc01 .. tc05 (or 1 .. 5) to run a single TC.
    const char* filter = (argc > 1) ? argv[1] : nullptr;

    if (filter && strcmp(filter, "--help") == 0) {
        printf("Usage: %s [tc01|tc02|tc03|tc04|tc05]\n"
               "  No argument runs all TCs.\n", argv[0]);
        return 0;
    }

    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
        tc_skip("TC-01..TC-05", "no GPU found");
        goto done;
    }

    {
        hipDeviceProp_t prop{};
        HIP_CHECK(hipGetDeviceProperties(&prop, 0));
        printf("arch   : %s\n", prop.gcnArchName);
        if (filter) printf("filter : %s\n", filter);
        printf("\n");

#ifdef EXPECTED_GPU_ARCH
        // Defined only by the Windows build. A binary built for another arch
        // does not run its kernels, and the zeros read back would pass some
        // cases by accident. Stop on a mismatch instead.
        {
#define VDOT4_STR2(x) #x
#define VDOT4_STR(x) VDOT4_STR2(x)
            const char* built = VDOT4_STR(EXPECTED_GPU_ARCH);
            const size_t dev_len = strcspn(prop.gcnArchName, ":");
            if (dev_len != strlen(built) ||
                strncmp(prop.gcnArchName, built, dev_len) != 0) {
                snprintf(s_msg, sizeof(s_msg),
                         "GPU_ARCH mismatch: built for %s, device is %.*s",
                         built, (int)dev_len, prop.gcnArchName);
                tc_fail("arch check", s_msg);
                goto done;
            }
        }
#endif

        int *d_out;
        HIP_CHECK(hipMalloc(&d_out, sizeof(int)));

        bool run_all = (filter == nullptr);
        if (run_all || strcmp(filter,"tc01")==0 || strcmp(filter,"1")==0) run_tc01(d_out);
        if (run_all || strcmp(filter,"tc02")==0 || strcmp(filter,"2")==0) run_tc02();
        if (run_all || strcmp(filter,"tc03")==0 || strcmp(filter,"3")==0) run_tc03(d_out);
        if (run_all || strcmp(filter,"tc04")==0 || strcmp(filter,"4")==0) run_tc04(d_out);
        if (run_all || strcmp(filter,"tc05")==0 || strcmp(filter,"5")==0) run_tc05(d_out);

        HIP_CHECK(hipFree(d_out));
    }

done:
    printf("\n=== summary ===\n");
    printf("  PASS : %d\n  FAIL : %d\n  SKIP : %d\n", s_pass, s_fail, s_skip);
    return s_fail > 0 ? 1 : 0;
}

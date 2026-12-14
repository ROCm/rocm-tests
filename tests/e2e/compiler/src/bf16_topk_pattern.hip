// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Self-contained reproducer for an AMDGPU backend codegen regression class:
// a missing legalization rule for ordered floating-point SETCC (setolt /
// setogt / setole / setoge) when the operands are __bf16 (the native
// bfloat16 type that __hip_bfloat16 lowers to inside the compiler). An
// affected backend marks __bf16 legal but has no selection pattern for
// ordered comparisons on it, so an aggressive optimization level (one that
// keeps the SETCC node live instead of folding it through f32) triggers a
// "Cannot select" backend abort:
//
//   fatal error: error in backend: Cannot select: t.. : i64 = SETCC ..., setolt:ch
//
// This file exercises:
//   * All 6 device-side comparison operators (<, >, <=, >=, ==, !=) on
//     __hip_bfloat16 -- these inline to __hlt/__hgt/__hle/__hge/__heq/__hne,
//     which in turn perform a native (__bf16) compare. That is the exact
//     SETCC node that is affected by this bug class.
//   * The vectorised pair type __hip_bfloat162, so we also cover SETCC on
//     v2bf16.
//   * A top-K-style partial selection sort, the structural shape a bf16
//     top-K / ranking kernel uses. Partial sort is important: it keeps the
//     comparisons live under aggressive optimization so they are not folded
//     away.
//
// PASS criterion: this file compiles cleanly with hipcc at every -O level,
// for every ROCm-supported --offload-arch.
//
// FAIL criterion: hipcc / its LLVM backend prints any of:
//      "fatal error: error in backend"
//      "Cannot select"
//      "LLVM ERROR"
//   in stderr, or returns a non-zero exit code.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

#include <cstddef>
#include <cstdint>

// ---------------------------------------------------------------------------
// Numeric bounds, inlined here (rather than pulled from a shared helper
// namespace) so this file is truly standalone. Use the public bit-cast
// helper __ushort_as_bfloat16() rather than poking the (protected) raw field.
// ---------------------------------------------------------------------------
__device__ __host__ inline __hip_bfloat16 bf16_lower_bound() {
    return __ushort_as_bfloat16(static_cast<unsigned short>(0xFF80U));   // -inf
}

__device__ __host__ inline __hip_bfloat16 bf16_upper_bound() {
    return __ushort_as_bfloat16(static_cast<unsigned short>(0x7F80U));   // +inf
}

// ---------------------------------------------------------------------------
// Comparators that go straight through the bf16 operators. Templating on the
// comparator forces the compiler to inline a *bf16* SETCC node at the call
// site rather than promote both operands to float at AST level.
// ---------------------------------------------------------------------------
struct LessBF16 {
    __device__ bool operator()(const __hip_bfloat16& a, const __hip_bfloat16& b) const {
        return a < b;   // -> __hlt -> __bf16 setolt
    }
};
struct GreaterBF16 {
    __device__ bool operator()(const __hip_bfloat16& a, const __hip_bfloat16& b) const {
        return a > b;   // setogt
    }
};
struct LessEqBF16 {
    __device__ bool operator()(const __hip_bfloat16& a, const __hip_bfloat16& b) const {
        return a <= b;  // setole
    }
};
struct GreaterEqBF16 {
    __device__ bool operator()(const __hip_bfloat16& a, const __hip_bfloat16& b) const {
        return a >= b;  // setoge
    }
};
struct EqualBF16 {
    __device__ bool operator()(const __hip_bfloat16& a, const __hip_bfloat16& b) const {
        return a == b;  // setoeq
    }
};
struct NotEqualBF16 {
    __device__ bool operator()(const __hip_bfloat16& a, const __hip_bfloat16& b) const {
        return a != b;  // setune / setone
    }
};

// ---------------------------------------------------------------------------
// Top-K kernel by partial selection sort, parameterised on the comparator.
// This is structurally the pattern used by production bf16 top-K kernels.
//
// Note: the inner loop keeps two bf16 values live across the comparison; an
// aggressive optimization level schedules the SETCC node early, which is what
// triggers this bug class on an affected backend.
// ---------------------------------------------------------------------------
template <typename Cmp>
__device__ void topk_partial_sort(__hip_bfloat16* __restrict__ buf,
                                  int n, int k,
                                  Cmp cmp) {
    for (int i = 0; i < k && i < n; ++i) {
        int best = i;
        for (int j = i + 1; j < n; ++j) {
            if (cmp(buf[j], buf[best])) {
                best = j;
            }
        }
        if (best != i) {
            __hip_bfloat16 tmp = buf[i];
            buf[i] = buf[best];
            buf[best] = tmp;
        }
    }
}

// All six comparison operators forced into the optimizer's path. We use a
// volatile sink so aggressive optimization cannot DCE the comparisons.
__device__ uint32_t cmp_sink;

__device__ void exercise_all_bf16_cmp_ops(__hip_bfloat16 a, __hip_bfloat16 b) {
    uint32_t acc = 0;
    acc |= (a <  b) ? 1u  : 0u;   // setolt
    acc |= (a >  b) ? 2u  : 0u;   // setogt
    acc |= (a <= b) ? 4u  : 0u;   // setole
    acc |= (a >= b) ? 8u  : 0u;   // setoge
    acc |= (a == b) ? 16u : 0u;   // setoeq
    acc |= (a != b) ? 32u : 0u;   // setone / setune
    atomicOr(&cmp_sink, acc);
}

// ---------------------------------------------------------------------------
// __hip_bfloat162 (v2bf16) coverage. The vector type goes through a different
// legalization path (v2bf16 SETCC) and is historically the second-most common
// place this class of bug appears.
// ---------------------------------------------------------------------------
__device__ void exercise_all_bf16x2_cmp_ops(__hip_bfloat162 a, __hip_bfloat162 b) {
    uint32_t acc = 0;
    acc |= (a <  b) ? 1u  : 0u;
    acc |= (a >  b) ? 2u  : 0u;
    acc |= (a <= b) ? 4u  : 0u;
    acc |= (a >= b) ? 8u  : 0u;
    acc |= (a == b) ? 16u : 0u;
    acc |= (a != b) ? 32u : 0u;
    atomicOr(&cmp_sink, acc);
}

// ---------------------------------------------------------------------------
// Public kernels. This file is only ever compiled (-c), never linked or run.
// The names are exported so that even at an aggressive opt level with
// default-visibility, the compiler must emit and codegen each comparator path.
// ---------------------------------------------------------------------------
extern "C" __global__
void topk_less_kernel(__hip_bfloat16* buf, int n, int k) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        topk_partial_sort(buf, n, k, LessBF16{});
    }
}

extern "C" __global__
void topk_greater_kernel(__hip_bfloat16* buf, int n, int k) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        topk_partial_sort(buf, n, k, GreaterBF16{});
    }
}

extern "C" __global__
void topk_less_eq_kernel(__hip_bfloat16* buf, int n, int k) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        topk_partial_sort(buf, n, k, LessEqBF16{});
    }
}

extern "C" __global__
void topk_greater_eq_kernel(__hip_bfloat16* buf, int n, int k) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        topk_partial_sort(buf, n, k, GreaterEqBF16{});
    }
}

extern "C" __global__
void exercise_cmp_ops_kernel(const __hip_bfloat16*  ain,
                             const __hip_bfloat16*  bin,
                             const __hip_bfloat162* ain2,
                             const __hip_bfloat162* bin2,
                             int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < n) {
        exercise_all_bf16_cmp_ops(ain[t], bin[t]);
        exercise_all_bf16x2_cmp_ops(ain2[t], bin2[t]);
    }
}

// Templated-comparator-object-inside-a-partial-sort shape: comparator
// functors stored as typed locals and passed into an inlined partial sort.
// This is the exact shape that historically triggers this bug class.
extern "C" __global__
void topk_comparator_object_pattern_kernel(__hip_bfloat16* __restrict__ buf,
                                           int n, int k) {
    LessBF16    cmp_lt;
    GreaterBF16 cmp_gt;
    NotEqualBF16 cmp_ne;

    if (threadIdx.x == 0 && blockIdx.x == 0) {
        topk_partial_sort(buf, n, k, cmp_lt);

        for (int i = 0; i < k - 1; ++i) {
            if (cmp_gt(buf[i + 1], buf[i]) && cmp_ne(buf[i + 1], buf[i])) {
                __hip_bfloat16 t = buf[i];
                buf[i] = buf[i + 1];
                buf[i + 1] = t;
            }
        }
    }
}

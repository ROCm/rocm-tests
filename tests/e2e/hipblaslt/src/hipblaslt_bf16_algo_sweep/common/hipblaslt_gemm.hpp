// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#ifndef HIPBLASLT_GEMM_HPP
#define HIPBLASLT_GEMM_HPP 1

#define __HIP_DISABLE_CPP_FUNCTIONS__
#define LEGACY_HIPBLAS_DIRECT

#define __HIP__

#include <hip/hip_fp16.h>
#include <hip/hip_complex.h>
#include <iostream>
#include <optional>

#include "common/common.h"

#include <hipblas/hipblas.h> // hipblasStatusToString
#include <hipblaslt/hipblaslt.h>

#define MOVABLE_HANDLE(Class)           \
    Class(Class&) = delete;             \
    Class& operator=(Class&) = delete;  \
    Class(Class&& rhs) {                \
      *this = std::move(rhs);           \
    }                                   \
    Class& operator=(Class&& rhs) {     \
      std::swap(handle, rhs.handle);  \
      return *this;                     \
    }                                   \
    Class() = default

#define CHK_HIPBLASLT(error)                                                         \
    do {                                                                             \
        auto _chk_hipblaslt_status = (error);                                        \
        if (_chk_hipblaslt_status != HIPBLAS_STATUS_SUCCESS) {                       \
            fprintf(stderr, "hipBLASLt error %s at %s:%d\n",                         \
                    hipblasStatusToString(_chk_hipblaslt_status), __FILE__,         \
                    __LINE__);                                                       \
            throw 0;                                                                 \
        }                                                                            \
    } while (0)

#define SET_ATTR(setter, handle, attr, value) \
  CHK_HIPBLASLT(setter(handle, attr, &value, sizeof(decltype(value))))

template <typename T>
void SetAttr(hipblasLtMatrixLayout_t handle,
                    hipblasLtMatrixLayoutAttribute_t attr, T value) {
  SET_ATTR(hipblasLtMatrixLayoutSetAttribute, handle, attr, value);
}

template <typename T>
void SetAttr(hipblasLtMatmulDesc_t handle,
                    hipblasLtMatmulDescAttributes_t attr, T value) {
  SET_ATTR(hipblasLtMatmulDescSetAttribute, handle, attr, value);
}
template <typename T>
void SetAttr(hipblasLtMatmulPreference_t handle,
                    hipblasLtMatmulPreferenceAttributes_t attr, T value) {
  SET_ATTR(hipblasLtMatmulPreferenceSetAttribute, handle, attr,
                  value);
}

template < class T >
constexpr hipDataType HipBlasltType(const T *) {

  if constexpr (std::is_same_v<T, hipblaslt_bf8>)
    return HIP_R_8F_E5M2;
  if constexpr (std::is_same_v<T, hipblaslt_f8>)
    return HIP_R_8F_E4M3;
  if constexpr (std::is_same_v<T, __half>)
    return HIP_R_16F;
  if constexpr (std::is_same_v<T, hip_bfloat16>)
    return HIP_R_16BF;
  if constexpr (std::is_same_v<T, float>)
    return HIP_R_32F;
  if constexpr (std::is_same_v<T, double>)
    return HIP_R_64F;
  if constexpr (std::is_same_v<T, int32_t>)
    return HIP_R_32I;
  if constexpr (std::is_same_v<T, int8_t>)
    return HIP_R_8I;
  if constexpr (std::is_same_v<T, hipFloatComplex>)
    return HIP_C_32F;
  if constexpr (std::is_same_v<T, hipDoubleComplex>)
    return HIP_C_64F;

  return (hipDataType)-1;
}

struct HipMatrixLayout {

    MOVABLE_HANDLE(HipMatrixLayout);

    HipMatrixLayout(hipDataType type, size_t num_rows, size_t num_cols,
          hipblasLtOrder_t order, size_t batch_size = 1,
          std::optional<int64_t> leading_dim_stride = std::nullopt,
          std::optional<int64_t> batch_stride = std::nullopt)
    {
      if (!leading_dim_stride) {
        leading_dim_stride = (order == HIPBLASLT_ORDER_ROW) ? num_cols : num_rows;
      }
      CHK_HIPBLASLT(hipblasLtMatrixLayoutCreate(
        &handle, type, num_rows, num_cols, *leading_dim_stride));

      // Wrap hipblas handle immediately, so it is cleaned up if an error occurs.
      SetAttr(handle, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                              static_cast<int32_t>(batch_size));

      if (!batch_stride) {
        batch_stride = (batch_size > 1) ? num_rows * num_cols : 0;
      }

      SetAttr(handle, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
            *batch_stride);
    }
    ~HipMatrixLayout() {
      if(handle != hipblasLtMatrixLayout_t{}) {
        (void)hipblasLtMatrixLayoutDestroy(handle);
      }
    }
    hipblasLtMatrixLayout_t handle{};
};

struct HipMatmulDesc {

    MOVABLE_HANDLE(HipMatmulDesc);

    HipMatmulDesc(hipblasComputeType_t compute_type, hipDataType scale_type,
        hipblasOperation_t trans_a, hipblasOperation_t trans_b,
        hipblasLtEpilogue_t epilogue) {

      CHK_HIPBLASLT(hipblasLtMatmulDescCreate(
        &handle, compute_type, scale_type));
        // Wrap hipblas handle immediately, so it is cleaned up if an error occurs.

      SetAttr(handle, HIPBLASLT_MATMUL_DESC_TRANSA, trans_a);
      SetAttr(handle, HIPBLASLT_MATMUL_DESC_TRANSB, trans_b);
      SetAttr(handle, HIPBLASLT_MATMUL_DESC_EPILOGUE, epilogue);
    }
    ~HipMatmulDesc() {
      if(handle != hipblasLtMatmulDesc_t{}) {
        hipblasLtMatmulDescDestroy(handle);
      }
    }
    hipblasLtMatmulDesc_t handle{};
  };

struct MatmulPlan {

  HipMatmulDesc desc;
  HipMatrixLayout matA, matB, matC, matD;
};

struct BlasLtGemm {
  BlasLtGemm() {
    CHK_HIPBLASLT(hipblasLtCreate(&blas_lt_));
  }

  ~BlasLtGemm() {
    (void)hipblasLtDestroy(blas_lt_);
    if(workspace_ != nullptr) {
      (void)hipFree(workspace_);
    }
  }

  struct Config {
    hipblasOperation_t trans_a;
    hipblasOperation_t trans_b;
    hipblasComputeType_t compute_type;
    hipblasLtOrder_t   orderA;
    hipblasLtOrder_t   orderB;
    hipblasLtOrder_t   orderCD;
    uint64_t            m;
    uint64_t            n;
    uint64_t            k;
    uint64_t batch_size;
    hipblasLtEpilogue_t epilogue;
    uint64_t            max_algorithms;
    uint64_t            max_workspace_size;
    bool                use_ascale;
    bool                use_bscale;
    hipStream_t        stream;
  };

  auto handle() { return blas_lt_; }

  bool hasBias(hipblasLtEpilogue_t epi) {
    return (epi == HIPBLASLT_EPILOGUE_BIAS ||
            epi == HIPBLASLT_EPILOGUE_RELU_BIAS ||
            epi == HIPBLASLT_EPILOGUE_GELU_BIAS ||
            epi == HIPBLASLT_EPILOGUE_GELU_AUX_BIAS);
  }

  template < class TypeA, class TypeB, class TypeC, class TypeD, class Scalar >
  MatmulPlan createPlan(const TypeA *dA, const TypeB *dB, const TypeC *dC, const TypeD *dBias,
      TypeD *dD, Scalar alpha, Scalar beta, const Config& cfg) {

    auto rowA = cfg.m, colA = cfg.k,
         rowB = cfg.k, colB = cfg.n;

    if (cfg.trans_a != HIPBLAS_OP_N) std::swap(rowA, colA);
    if (cfg.trans_b != HIPBLAS_OP_N) std::swap(rowB, colB);

    MatmulPlan plan = {
      .desc = HipMatmulDesc(cfg.compute_type, HipBlasltType(&alpha),
            cfg.trans_a, cfg.trans_b, cfg.epilogue),
      .matA = HipMatrixLayout(HipBlasltType(dA), rowA, colA, cfg.orderA, cfg.batch_size, rowA),
      .matB = HipMatrixLayout(HipBlasltType(dB), rowB, colB, cfg.orderB, cfg.batch_size, rowB),
      .matC = HipMatrixLayout(HipBlasltType(dC), cfg.m, cfg.n, cfg.orderCD, cfg.batch_size),
      .matD = HipMatrixLayout(HipBlasltType(dD), cfg.m, cfg.n, cfg.orderCD, cfg.batch_size),
    };

    return std::move(plan);
  }

  template < class TypeD >
  std::vector< hipblasLtMatmulHeuristicResult_t > getAlgorithms(
          const MatmulPlan& plan, const Config& cfg, const TypeD *dBias) {
     // Set User Preference attributes
    hipblasLtMatmulPreference_t pref;
    CHK_HIPBLASLT(hipblasLtMatmulPreferenceCreate(&pref));
    CHK_HIPBLASLT(hipblasLtMatmulPreferenceSetAttribute(pref,
                                              HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &cfg.max_workspace_size,
                                              sizeof(cfg.max_workspace_size)));

    static int64_t dummy = 0xF0F0F0F0; // actually it's enough to set some non-zero value
    if (hasBias(cfg.epilogue)) {
      auto dtype = HipBlasltType(dBias);
      CHK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
         plan.desc.handle, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
             &dtype, sizeof(hipDataType)));

      CHK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
         plan.desc.handle, HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
             &dummy, sizeof(void *)));
    }

    if (cfg.use_ascale) {
      CHK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
         plan.desc.handle, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,
             &dummy, sizeof(void *)));
    }
    if (cfg.use_bscale) {
      CHK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
         plan.desc.handle, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,
             &dummy, sizeof(void *)));
    }

    std::vector< hipblasLtMatmulHeuristicResult_t >
        algo_results(cfg.max_algorithms), filtered;
    int returnedAlgoCount = 0;
    CHK_HIPBLASLT(hipblasLtMatmulAlgoGetHeuristic(blas_lt_, plan.desc.handle,
                     plan.matA.handle, plan.matB.handle, plan.matC.handle, plan.matD.handle,
                     pref, cfg.max_algorithms, algo_results.data(),
                     &returnedAlgoCount));
    hipblasLtMatmulPreferenceDestroy(pref);

    if(returnedAlgoCount == 0) {
        ThrowError<>("No valid solutions found!");
    }
    filtered.reserve(returnedAlgoCount);

    for(uint32_t i = 0; i < returnedAlgoCount; i++) {
      if(algo_results[i].state == HIPBLAS_STATUS_SUCCESS) {
        filtered.push_back(algo_results[i]);
      }
    }
    return filtered;
  }

  template < class TypeA, class TypeB, class TypeC, class TypeD, class Scalar >
  void run(const TypeA *dA, const TypeB *dB, const TypeC *dC, const TypeD *dBias,
      TypeD *dD, Scalar alpha, Scalar beta,
      const Scalar *dScaleA, const Scalar *dScaleB,
      const Config& cfg,
      const MatmulPlan& plan, hipblasLtMatmulHeuristicResult_t algo)
  {
    if (hasBias(cfg.epilogue)) {
      auto dtype = HipBlasltType(dBias);
      CHK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
        plan.desc.handle, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
            &dtype, sizeof(hipDataType)));

      CHK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
        plan.desc.handle, HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
              &dBias, sizeof(void *)));
    }

    if (cfg.use_ascale && dScaleA != nullptr) {
      CHK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
         plan.desc.handle, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER,
             &dScaleA, sizeof(void *)));
    }

    if (cfg.use_bscale && dScaleB != nullptr) {
      CHK_HIPBLASLT(hipblasLtMatmulDescSetAttribute(
         plan.desc.handle, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER,
             &dScaleB, sizeof(void *)));
    }

    if(algo.workspaceSize > workspace_sz_) {
      if(workspace_ != nullptr) {
        CHK(hipFree(workspace_));
      }
      workspace_sz_ = algo.workspaceSize;
      CHK(hipMalloc(&workspace_, workspace_sz_));
    }
    CHK_HIPBLASLT(hipblasLtMatmul(blas_lt_, plan.desc.handle, &alpha,
                 dA, plan.matA.handle,
                 dB, plan.matB.handle, &beta,
                 dC, plan.matC.handle,
                 dD, plan.matD.handle,
                 &algo.algo,
                 workspace_, workspace_sz_, cfg.stream));
  }

 private:
  void *workspace_ = nullptr;
  size_t workspace_sz_ = 0;
  hipblasLtHandle_t blas_lt_;
};

#endif // HIPBLASLT_GEMM_HPP

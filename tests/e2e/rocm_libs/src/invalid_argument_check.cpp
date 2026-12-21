// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Calls one public API with an invalid argument and reports how it was handled.
// argv[1] selects the case. Exit 0 when the call was rejected with an error code
// (or handled correctly), 1 when it was silently accepted or produced wrong
// results. A crash or hang is visible to the caller as a signal or timeout.
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <miopen/miopen.h>
#include <rccl/rccl.h>
#include <rocfft/rocfft.h>
#include <rocrand/rocrand.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

static const size_t MB = static_cast<size_t>(1) << 20;
static hsa_agent_t g_gpu, g_cpu;
static bool g_have_gpu = false, g_have_cpu = false, g_have_pool = false, g_have_cpu_pool = false;
static hsa_amd_memory_pool_t g_pool, g_cpu_pool;

static hsa_status_t on_agent(hsa_agent_t a, void*) {
  hsa_device_type_t t;
  hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
  if (t == HSA_DEVICE_TYPE_GPU && !g_have_gpu) { g_gpu = a; g_have_gpu = true; }
  if (t == HSA_DEVICE_TYPE_CPU && !g_have_cpu) { g_cpu = a; g_have_cpu = true; }
  return HSA_STATUS_SUCCESS;
}

static hsa_status_t on_pool(hsa_amd_memory_pool_t p, void* cpu) {
  hsa_amd_segment_t seg; uint32_t flags = 0; bool alloc = false;
  hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
  hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
  hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED, &alloc);
  if (seg != HSA_AMD_SEGMENT_GLOBAL || !alloc) return HSA_STATUS_SUCCESS;
  if (cpu) { if (!g_have_cpu_pool) { g_cpu_pool = p; g_have_cpu_pool = true; } }
  else if (!(flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_FINE_GRAINED) && !g_have_pool) { g_pool = p; g_have_pool = true; }
  return HSA_STATUS_SUCCESS;
}

static bool hsa_setup() {
  if (hsa_init() != HSA_STATUS_SUCCESS) return false;
  hsa_iterate_agents(on_agent, nullptr);
  if (!g_have_gpu || !g_have_cpu) return false;
  hsa_amd_agent_iterate_memory_pools(g_gpu, on_pool, nullptr);
  hsa_amd_agent_iterate_memory_pools(g_cpu, on_pool, &g_cpu);
  return g_have_pool && g_have_cpu_pool;
}

static bool hsa_copy(void* dst, hsa_agent_t da, const void* src, hsa_agent_t sa, size_t n) {
  hsa_signal_t s;
  hsa_signal_create(1, 0, nullptr, &s);
  if (hsa_amd_memory_async_copy(dst, da, src, sa, n, 0, nullptr, s) != HSA_STATUS_SUCCESS) return false;
  hsa_signal_wait_scacquire(s, HSA_SIGNAL_CONDITION_LT, 1, UINT64_MAX, HSA_WAIT_STATE_BLOCKED);
  hsa_signal_destroy(s);
  return true;
}

static int verdict(bool rejected, const char* what) {
  std::printf("%s: %s\n", rejected ? "REJECTED" : "ACCEPTED", what);
  std::fflush(stdout);
  return rejected ? 0 : 1;
}

// hsa_amd_vmem_map with a non-zero offset must fail or map that offset.
static int vmem_map_offset() {
  if (!hsa_setup()) return 2;
  void *va1 = nullptr, *va2 = nullptr, *src = nullptr, *back = nullptr;
  hsa_amd_vmem_alloc_handle_t h;
  hsa_amd_memory_access_desc_t rw = {HSA_ACCESS_PERMISSION_RW, g_gpu};
  hsa_amd_vmem_address_reserve(&va1, 4 * MB, 0, 0);
  hsa_amd_vmem_address_reserve(&va2, 2 * MB, 0, 0);
  hsa_amd_vmem_handle_create(g_pool, 4 * MB, MEMORY_TYPE_NONE, 0, &h);
  if (hsa_amd_vmem_map(va1, 4 * MB, 0, h, 0) != HSA_STATUS_SUCCESS) return 2;
  if (hsa_amd_vmem_map(va2, 2 * MB, 2 * MB, h, 0) != HSA_STATUS_SUCCESS) return verdict(true, "map with a non-zero offset returned an error");
  if (hsa_amd_vmem_set_access(va1, 4 * MB, &rw, 1) != HSA_STATUS_SUCCESS || hsa_amd_vmem_set_access(va2, 2 * MB, &rw, 1) != HSA_STATUS_SUCCESS) return 2;
  if (hsa_amd_memory_pool_allocate(g_cpu_pool, 4 * MB, 0, &src) != HSA_STATUS_SUCCESS || hsa_amd_memory_pool_allocate(g_cpu_pool, 4 * MB, 0, &back) != HSA_STATUS_SUCCESS) return 2;
  hsa_amd_agents_allow_access(1, &g_gpu, nullptr, src);
  hsa_amd_agents_allow_access(1, &g_gpu, nullptr, back);
  std::memset(src, 0x11, 2 * MB);
  std::memset(static_cast<char*>(src) + 2 * MB, 0x22, 2 * MB);
  std::memset(back, 0, 4 * MB);
  if (!hsa_copy(va1, g_gpu, src, g_cpu, 4 * MB) || !hsa_copy(back, g_cpu, va2, g_gpu, 2 * MB)) return 2;
  const unsigned char seen = *static_cast<unsigned char*>(back);
  return verdict(seen == 0x22, seen == 0x22 ? "offset honoured" : "map returned success but mapped offset 0");
}

// hsa_amd_vmem_set_access on part of a mapping must fail or leave the rest unchanged.
static int vmem_partial_access() {
  if (!hsa_setup()) return 2;
  void* va = nullptr;
  hsa_amd_vmem_alloc_handle_t h;
  hsa_amd_memory_access_desc_t rw = {HSA_ACCESS_PERMISSION_RW, g_gpu}, none = {HSA_ACCESS_PERMISSION_NONE, g_gpu};
  hsa_amd_vmem_address_reserve(&va, 4 * MB, 0, 0);
  hsa_amd_vmem_handle_create(g_pool, 4 * MB, MEMORY_TYPE_NONE, 0, &h);
  if (hsa_amd_vmem_map(va, 4 * MB, 0, h, 0) != HSA_STATUS_SUCCESS || hsa_amd_vmem_set_access(va, 4 * MB, &rw, 1) != HSA_STATUS_SUCCESS) return 2;
  if (hsa_amd_vmem_set_access(va, 2 * MB, &none, 1) != HSA_STATUS_SUCCESS) return verdict(true, "partial set_access returned an error");
  hsa_access_permission_t tail = HSA_ACCESS_PERMISSION_NONE;
  hsa_amd_vmem_get_access(static_cast<char*>(va) + 3 * MB, &tail, g_gpu);
  return verdict(tail == HSA_ACCESS_PERMISSION_RW, tail == HSA_ACCESS_PERMISSION_RW ? "rest of the mapping unchanged" : "partial set_access changed the whole mapping");
}

// rocrand_generate_poisson must reject a non-finite or absurd lambda.
static int poisson(double lambda) {
  if (hipInit(0) != hipSuccess || hipSetDevice(0) != hipSuccess) return 2;
  unsigned int* d = nullptr;
  if (hipMalloc(&d, 4096 * sizeof(unsigned int)) != hipSuccess) return 2;
  rocrand_generator g;
  if (rocrand_create_generator(&g, ROCRAND_RNG_PSEUDO_PHILOX4_32_10) != ROCRAND_STATUS_SUCCESS) return 2;
  rocrand_status st = rocrand_generate_poisson(g, d, 4096, lambda);
  hipDeviceSynchronize();
  return verdict(st != ROCRAND_STATUS_SUCCESS, st != ROCRAND_STATUS_SUCCESS ? "invalid lambda returned an error" : "invalid lambda returned success");
}

// MIOpen pooling with stride 0 must be rejected, not divide by zero.
static int pooling_stride() {
  miopenPoolingDescriptor_t p;
  miopenTensorDescriptor_t x;
  miopenCreatePoolingDescriptor(&p);
  miopenCreateTensorDescriptor(&x);
  miopenSet4dTensorDescriptor(x, miopenFloat, 1, 3, 32, 32);
  miopenStatus_t s = miopenSet2dPoolingDescriptor(p, miopenPoolingMax, 2, 2, 0, 0, 0, 0);
  if (s != miopenStatusSuccess) return verdict(true, "stride 0 rejected when the descriptor was set");
  int n = 0, c = 0, h = 0, w = 0;
  s = miopenGetPoolingForwardOutputDim(p, x, &n, &c, &h, &w);
  return verdict(s != miopenStatusSuccess, s != miopenStatusSuccess ? "stride 0 rejected when the output size was computed" : "stride 0 accepted");
}

// rocfft_plan_create must reject lengths whose product overflows size_t.
static int fft_length_overflow() {
  rocfft_setup();
  rocfft_plan plan = nullptr;
  size_t lengths[2] = {static_cast<size_t>(1) << 40, static_cast<size_t>(1) << 40};
  rocfft_status s = rocfft_plan_create(&plan, rocfft_placement_inplace, rocfft_transform_type_complex_forward, rocfft_precision_single, 2, lengths, 1, nullptr);
  return verdict(s != rocfft_status_success, s != rocfft_status_success ? "overflowing lengths rejected" : "plan created for 2^40 x 2^40");
}

// hipBLASLt must reject a leading dimension smaller than the row count.
static int matmul_leading_dim() {
  hipblasLtHandle_t h;
  if (hipblasLtCreate(&h) != HIPBLAS_STATUS_SUCCESS) return 2;
  const int64_t n = 64;
  hipblasLtMatrixLayout_t a, b, c;
  if (hipblasLtMatrixLayoutCreate(&a, HIP_R_32F, n, n, 32) != HIPBLAS_STATUS_SUCCESS) return verdict(true, "layout with ld < rows rejected");
  hipblasLtMatrixLayoutCreate(&b, HIP_R_32F, n, n, n);
  hipblasLtMatrixLayoutCreate(&c, HIP_R_32F, n, n, n);
  hipblasLtMatmulDesc_t d;
  hipblasLtMatmulDescCreate(&d, HIPBLAS_COMPUTE_32F, HIP_R_32F);
  hipblasLtMatmulPreference_t pref;
  hipblasLtMatmulPreferenceCreate(&pref);
  uint64_t ws = 32u << 20;
  hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  hipblasLtMatmulHeuristicResult_t res[1] = {};
  int found = 0;
  hipblasStatus_t s = hipblasLtMatmulAlgoGetHeuristic(h, d, a, b, c, c, pref, 1, res, &found);
  return verdict(s != HIPBLAS_STATUS_SUCCESS || found == 0, (s != HIPBLAS_STATUS_SUCCESS || found == 0) ? "ld < rows rejected by the heuristic" : "ld < rows accepted");
}

// ncclCommInitAll with zero devices must return an error, not crash.
static int comm_init_zero() {
  ncclComm_t comms[1] = {};
  ncclResult_t r = ncclCommInitAll(comms, 0, nullptr);
  return verdict(r != ncclSuccess, r != ncclSuccess ? "zero devices rejected" : "zero devices accepted");
}

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  const char* c = argv[1];
  if (!std::strcmp(c, "vmem_map_offset")) return vmem_map_offset();
  if (!std::strcmp(c, "vmem_partial_access")) return vmem_partial_access();
  if (!std::strcmp(c, "poisson_negative")) return poisson(-1.0);
  if (!std::strcmp(c, "poisson_nan")) return poisson(std::numeric_limits<double>::quiet_NaN());
  if (!std::strcmp(c, "poisson_inf")) return poisson(std::numeric_limits<double>::infinity());
  if (!std::strcmp(c, "pooling_stride")) return pooling_stride();
  if (!std::strcmp(c, "fft_length_overflow")) return fft_length_overflow();
  if (!std::strcmp(c, "matmul_leading_dim")) return matmul_leading_dim();
  if (!std::strcmp(c, "comm_init_zero")) return comm_init_zero();
  std::printf("unknown case %s\n", c);
  return 2;
}

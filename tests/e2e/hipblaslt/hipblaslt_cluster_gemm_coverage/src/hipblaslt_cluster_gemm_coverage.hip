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
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

// hipblaslt_cluster_gemm_coverage
//
// Per-rank GEMM coverage for the MI455 catalog combinations: framework-shaped
// matmuls through hipBLASLt, cluster (CD>1) vs non-cluster (CD1_1) baseline.

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#define HIP_CHECK(expr)                                                                    \
    do                                                                                     \
    {                                                                                      \
        hipError_t status_ = (expr);                                                       \
        if(status_ != hipSuccess)                                                          \
            throw std::runtime_error(std::string(#expr) + ": " + hipGetErrorString(status_)); \
    } while(false)

#define BLAS_CHECK(expr)                                                                   \
    do                                                                                     \
    {                                                                                      \
        hipblasStatus_t status_ = (expr);                                                  \
        if(status_ != HIPBLAS_STATUS_SUCCESS)                                              \
            throw std::runtime_error(std::string(#expr) + ": hipBLASLt status "            \
                                     + std::to_string(static_cast<int>(status_)));         \
    } while(false)

namespace {

constexpr const char* kTestName = "hipblaslt_cluster_gemm_coverage";
// alpha = 1/K makes every output element exactly 1.0, which every catalog dtype
// represents. D therefore stays in the catalog dtype: the fp8 cluster solutions
// this suite exists to score are fp8-in / fp8-out, so an fp32 D would silently
// drop them from the candidate list.
constexpr double      kExpected = 1.0;
constexpr double      kPerfMin  = 0.98;
// Cluster and non-cluster candidates kept per row for the timed A/B comparison.
constexpr size_t      kMaxCandidates = 4;

enum class DType
{
    BF16,
    FP16,
    FP8_E4M3,
    FP8_E5M2
};

struct Layer
{
    std::string name;
    int64_t     m = 0, n = 0, k = 0;
    bool        require_cluster = true;
};

struct Workload
{
    std::string        id;
    std::string        framework;
    std::string        model;
    std::string        model_scale; // catalog parallelism (shapes), not the run topology
    std::vector<DType> dtypes;
    std::vector<Layer> layers;
};

struct RunTopology
{
    std::string id;
    std::string description;
    int         nodes         = 1;
    int         gpus_per_node = 4;
    int         required_gpus = 4;
    bool        th6_switch    = false;
};

struct Options
{
    std::string  subtest;
    std::string  topology_id           = "1P4G";
    bool         list_only             = false;
    bool         list_topologies       = false;
    int          warmup                = 8;
    int          launches              = 32;
    int          algo_count            = 32;
    size_t       workspace_bytes       = 128ull << 20;
    double       perf_ratio_min        = kPerfMin;
    bool         allow_partial_topology = false;
    bool         ai_nic                = false;
    std::string  report                = "report.json";
    RunTopology  topology{};
};

class SetupError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

template <typename T>
__global__ void fill_ones(T* data, size_t count)
{
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < count)
        data[i] = T(1.0f);
}

const char* dtype_name(DType d)
{
    switch(d)
    {
    case DType::BF16:
        return "bf16";
    case DType::FP16:
        return "fp16";
    case DType::FP8_E4M3:
        return "fp8_e4m3";
    case DType::FP8_E5M2:
        return "fp8_e5m2";
    }
    return "unknown";
}

hipDataType hip_type(DType d)
{
    switch(d)
    {
    case DType::BF16:
        return HIP_R_16BF;
    case DType::FP16:
        return HIP_R_16F;
    case DType::FP8_E4M3:
        return HIP_R_8F_E4M3;
    case DType::FP8_E5M2:
        return HIP_R_8F_E5M2;
    }
    throw SetupError("unsupported dtype");
}

size_t elem_bytes(DType d)
{
    return (d == DType::BF16 || d == DType::FP16) ? 2 : 1;
}

// One ulp at 1.0 for the storage format. The exact result is 1.0, so anything
// the hardware rounds differently is a real numeric difference, not quantization.
double output_tolerance(DType d)
{
    switch(d)
    {
    case DType::BF16:
        return 0.0078125; // 7 mantissa bits
    case DType::FP16:
        return 0.0009765625; // 10 mantissa bits
    case DType::FP8_E4M3:
        return 0.125; // 3 mantissa bits
    case DType::FP8_E5M2:
        return 0.25; // 2 mantissa bits
    }
    return 0.125;
}

std::vector<std::string> subtest_ids()
{
    return {"pytorch_eager_llama3_8b",
            "vllm_llama31_70b_tp",
            "sglang_mixtral_8x7b_moe",
            "vllm_sglang_deepseek_v3_mla",
            "pytorch_inductor_flux1_dev",
            "megatron_llama31_405b_dp_tp"};
}

std::string ascii_upper(std::string text)
{
    for(char& c : text)
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return text;
}

std::vector<RunTopology> topology_catalog()
{
    return {
        {"1P4G", "one node, four GPUs (current lab default)", 1, 4, 4, false},
        {"2x1P4G", "two 1P4G nodes, eight GPUs", 2, 4, 8, false},
        {"4x1P4G-TH6", "two 1P4G pairs plus TH6 switch, sixteen GPUs", 4, 4, 16, true},
    };
}

RunTopology parse_topology(std::string name)
{
    name.erase(std::remove_if(name.begin(), name.end(),
                              [](unsigned char c) { return std::isspace(c); }),
               name.end());
    const std::string key = ascii_upper(name);
    if(key == "1P4G")
        return topology_catalog()[0];
    if(key == "2X1P4G")
        return topology_catalog()[1];
    if(key == "4X1P4G-TH6" || key == "2X1P4G+2X1P4G-TH6" || key == "2X1P4G+2X1P4G+TH6")
        return topology_catalog()[2];
    throw SetupError("unknown topology '" + name
                     + "' (supported: 1P4G, 2x1P4G, 4x1P4G-TH6)");
}

Workload catalog(const std::string& id)
{
    if(id == "pytorch_eager_llama3_8b")
        return {id,
                "pytorch_eager",
                "Llama-3-8B",
                "1P1G",
                {DType::FP16, DType::BF16},
                {{"qkv_proj_decode", 16, 12288, 4096, true},
                 {"o_proj_decode", 16, 4096, 4096, true},
                 {"gate_up_proj_prefill", 2048, 28672, 4096, false},
                 {"down_proj_prefill", 2048, 4096, 14336, false}}};

    if(id == "vllm_llama31_70b_tp")
        return {id,
                "vllm",
                "Llama-3.1-70B",
                "8P_TP",
                {DType::BF16, DType::FP8_E4M3},
                {{"q_proj_decode", 16, 1024, 8192, true},
                 {"o_proj_decode", 16, 8192, 1024, true},
                 {"gate_proj_prefill", 2048, 3584, 8192, false},
                 {"down_proj_prefill", 2048, 8192, 3584, false}}};

    if(id == "sglang_mixtral_8x7b_moe")
        return {id,
                "sglang",
                "Mixtral-8x7B",
                "8P_TP_EP",
                {DType::FP8_E4M3, DType::FP8_E5M2},
                {{"router_decode", 16, 8, 4096, false},
                 {"expert_w1_decode", 32, 14336, 4096, true},
                 {"expert_w2_decode", 32, 4096, 14336, true},
                 {"expert_w3_prefill", 512, 14336, 4096, false}}};

    if(id == "vllm_sglang_deepseek_v3_mla")
        return {id,
                "vllm_sglang",
                "DeepSeek-V3",
                "16P_TP_EP",
                {DType::FP8_E4M3},
                {{"q_a_proj_decode", 16, 1536, 7168, true},
                 {"q_b_proj_decode", 16, 24576, 1536, true},
                 {"kv_a_proj_decode", 16, 576, 7168, true},
                 {"kv_b_proj_decode", 16, 32768, 512, true},
                 {"o_proj_prefill", 2048, 7168, 16384, false},
                 {"expert_fc1_prefill", 512, 2048, 7168, false}}};

    if(id == "pytorch_inductor_flux1_dev")
        return {id,
                "pytorch_inductor",
                "FLUX.1-Dev",
                "1P1G",
                {DType::FP16},
                {{"mmdit_qkv_tokens", 4096, 9216, 3072, true},
                 {"mmdit_out_tokens", 4096, 3072, 3072, true},
                 {"mmdit_fc1_spatial", 16384, 12288, 3072, true},
                 {"mmdit_fc2_spatial", 16384, 3072, 12288, true}}};

    if(id == "megatron_llama31_405b_dp_tp")
        return {id,
                "megatron_lm",
                "Llama-3.1-405B",
                "16P_DP_TP",
                {DType::BF16},
                {{"q_proj_train", 2048, 2048, 16384, true},
                 {"o_proj_train", 2048, 16384, 2048, true},
                 {"gate_proj_train", 4096, 6656, 16384, true},
                 {"down_proj_train", 4096, 16384, 6656, true}}};

    throw SetupError("unknown subtest: " + id);
}

[[noreturn]] void usage(int code)
{
    std::cout
        << kTestName << "\n\n"
        << "  --subtest NAME              one catalog combination (required unless listing)\n"
        << "  --topology NAME             1P4G (default), 2x1P4G, 4x1P4G-TH6\n"
        << "  --ai-nic                    optional AI NIC present (recorded; GEMMs stay local)\n"
        << "  --list-subtests             print subtest names\n"
        << "  --list-topologies           print run topologies and GPU counts\n"
        << "  --warmup N                  untimed launches per row (default 8)\n"
        << "  --launches N                timed launches per path (default 32)\n"
        << "  --algo-count N              heuristic candidates searched for CD>1 (default 32)\n"
        << "  --perf-ratio-min R          cluster/baseline throughput floor (default 0.98)\n"
        << "  --report PATH               JSON report (default report.json)\n"
        << "  --allow-partial-topology    run with fewer GPUs than the selected topology\n"
        << "  --help\n";
    std::exit(code);
}

Options parse_args(int argc, char** argv)
{
    Options opt;
    for(int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];
        auto        next = [&]() {
            if(++i >= argc)
                throw SetupError("missing value for " + arg);
            return std::string(argv[i]);
        };
        if(arg == "--subtest")
            opt.subtest = next();
        else if(arg == "--topology")
            opt.topology_id = next();
        else if(arg == "--list-subtests")
            opt.list_only = true;
        else if(arg == "--list-topologies")
            opt.list_topologies = true;
        else if(arg == "--warmup")
            opt.warmup = std::stoi(next());
        else if(arg == "--launches")
            opt.launches = std::stoi(next());
        else if(arg == "--algo-count")
            opt.algo_count = std::stoi(next());
        else if(arg == "--perf-ratio-min")
            opt.perf_ratio_min = std::stod(next());
        else if(arg == "--report")
            opt.report = next();
        else if(arg == "--allow-partial-topology")
            opt.allow_partial_topology = true;
        else if(arg == "--ai-nic")
            opt.ai_nic = true;
        else if(arg == "--help" || arg == "-h")
            usage(0);
        else
            throw SetupError("unknown argument: " + arg);
    }
    if(opt.warmup < 1 || opt.launches < 1 || opt.algo_count < 1)
        throw SetupError("warmup, launches, and algo-count must be positive");
    if(!opt.list_only && !opt.list_topologies)
        opt.topology = parse_topology(opt.topology_id);
    return opt;
}

std::pair<int, int> cluster_dim(const std::string& solution)
{
    std::smatch match;
    if(std::regex_search(solution, match, std::regex("(?:^|_)CD([0-9]+)_([0-9]+)(?:_[0-9]+)?(?:_|$)")))
        return {std::stoi(match[1]), std::stoi(match[2])};
    return {1, 1};
}

bool cluster_kernel_name(const std::string& solution)
{
    std::smatch match;
    if(std::regex_search(solution, match, std::regex("(?:^|_)CD([0-9]+)_([0-9]+)(?:_[0-9]+)?(?:_|$)")))
        return std::stoi(match[1]) * std::stoi(match[2]) > 1;
    const std::string lower = solution;
    return lower.find("split_cluster_barrier") != std::string::npos
        || lower.find("cluster_barrier_group") != std::string::npos
        || lower.find("async_store_split_cluster") != std::string::npos
        || lower.find("spatial_cluster") != std::string::npos;
}

bool tile_compatible(const Layer& layer, const std::string& solution)
{
    std::smatch match;
    if(!std::regex_search(solution, match, std::regex("(?:^|_)MT([0-9]+)x([0-9]+)x[0-9]+")))
        return true;
    const int64_t tile_m = std::stoll(match[1]);
    const int64_t tile_n = std::stoll(match[2]);
    // Allow the overprovisioning used by small-M decode kernels, but do not force
    // a catalog-wide cluster tile onto pathological shapes such as an N=8 router.
    constexpr int64_t max_overhang = 16;
    return tile_m <= layer.m * max_overhang && tile_n <= layer.n * max_overhang;
}

std::string short_solution(const std::string& solution)
{
    if(solution.empty())
        return "<none>";
    std::string out;
    std::smatch match;
    if(std::regex_search(solution, match, std::regex("(?:^|_)(MT[0-9x]+)(?:_|$)")))
        out += match[1].str() + "_";
    const auto dim = cluster_dim(solution);
    return out + "CD" + std::to_string(dim.first) + "_" + std::to_string(dim.second);
}

void quiet_tensile_logs()
{
    const char* dbg = std::getenv("TENSILE_DEBUG");
    if(dbg && dbg[0] != '\0' && std::string(dbg) != "0")
        return;
    unsetenv("TENSILE_DB");
    unsetenv("HIPBLASLT_LOG_MASK");
}

std::string device_arch(const hipDeviceProp_t& props)
{
    std::string arch = props.gcnArchName;
    const auto  colon = arch.find(':');
    if(colon != std::string::npos)
        arch = arch.substr(0, colon);
    return arch;
}

bool tensile_dir_usable(const std::string& dir, const std::string& arch)
{
    const std::string lazy_zlib = dir + "/TensileLibrary_lazy_" + arch + ".dat.zlib";
    const std::string lazy_dat  = dir + "/TensileLibrary_lazy_" + arch + ".dat";
    const std::string kernels   = dir + "/Kernels.so-000-" + arch + ".hsaco";
    return access(lazy_zlib.c_str(), R_OK) == 0 || access(lazy_dat.c_str(), R_OK) == 0
        || access(kernels.c_str(), R_OK) == 0;
}

// This stack ships Tensile files under library/<arch>/, but hipBLASLt looks in
// library/ unless HIPBLASLT_TENSILE_LIBPATH points at the arch directory.
void configure_tensile_libpath(const hipDeviceProp_t& props)
{
    const char* existing = std::getenv("HIPBLASLT_TENSILE_LIBPATH");
    if(existing && existing[0] != '\0')
    {
        std::cout << "[FLOW] HIPBLASLT_TENSILE_LIBPATH=" << existing << '\n';
        return;
    }

    const char* rocm = std::getenv("ROCM_PATH");
    const std::string root = (rocm && rocm[0]) ? rocm : "/opt/rocm";
    const std::string arch = device_arch(props);
    const std::vector<std::string> candidates = {
        root + "/lib/hipblaslt/library/" + arch,
        root + "/lib/hipblaslt/library/" + arch + "v0",
        root + "/lib/hipblaslt/library",
    };
    for(const auto& dir : candidates)
    {
        if(!tensile_dir_usable(dir, arch))
            continue;
        if(setenv("HIPBLASLT_TENSILE_LIBPATH", dir.c_str(), 1) != 0)
            throw SetupError("failed to set HIPBLASLT_TENSILE_LIBPATH=" + dir);
        std::cout << "[FLOW] HIPBLASLT_TENSILE_LIBPATH=" << dir << '\n';
        return;
    }
    throw SetupError("hipBLASLt Tensile library for " + arch
                     + " not found under " + root + "/lib/hipblaslt/library"
                     + " (expected TensileLibrary_lazy_" + arch
                     + ".dat[.zlib]); set HIPBLASLT_TENSILE_LIBPATH");
}

std::string json_escape(const std::string& text)
{
    std::string out;
    for(char c : text)
    {
        if(c == '"' || c == '\\')
        {
            out.push_back('\\');
            out.push_back(c);
        }
        else if(c == '\n')
            out += "\\n";
        else
            out.push_back(c);
    }
    return out;
}

struct DeviceBuffer
{
    void* ptr = nullptr;
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t bytes)
    {
        if(bytes)
            HIP_CHECK(hipMalloc(&ptr, bytes));
    }
    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
    ~DeviceBuffer()
    {
        if(ptr)
            [[maybe_unused]] auto ignored = hipFree(ptr);
    }
};

struct BlasLtHandle
{
    hipblasLtHandle_t value{};
    BlasLtHandle() { BLAS_CHECK(hipblasLtCreate(&value)); }
    BlasLtHandle(const BlasLtHandle&) = delete;
    ~BlasLtHandle()
    {
        if(value)
            hipblasLtDestroy(value);
    }
};

void launch_fill(void* ptr, size_t count, DType dtype)
{
    const unsigned grid = static_cast<unsigned>((count + 255) / 256);
    switch(dtype)
    {
    case DType::BF16:
        fill_ones<hip_bfloat16><<<grid, 256>>>(static_cast<hip_bfloat16*>(ptr), count);
        break;
    case DType::FP16:
        fill_ones<__half><<<grid, 256>>>(static_cast<__half*>(ptr), count);
        break;
    case DType::FP8_E4M3:
        fill_ones<__hip_fp8_e4m3><<<grid, 256>>>(static_cast<__hip_fp8_e4m3*>(ptr), count);
        break;
    case DType::FP8_E5M2:
        fill_ones<__hip_fp8_e5m2><<<grid, 256>>>(static_cast<__hip_fp8_e5m2*>(ptr), count);
        break;
    }
    HIP_CHECK(hipGetLastError());
}

float load_f32(const std::uint8_t* raw, DType dtype, size_t i)
{
    switch(dtype)
    {
    case DType::BF16:
    {
        hip_bfloat16 v{};
        std::memcpy(&v, raw + i * 2, 2);
        return float(v);
    }
    case DType::FP16:
    {
        __half v{};
        std::memcpy(&v, raw + i * 2, 2);
        return __half2float(v);
    }
    case DType::FP8_E4M3:
    {
        __hip_fp8_e4m3 v{};
        std::memcpy(&v, raw + i, 1);
        return float(v);
    }
    case DType::FP8_E5M2:
    {
        __hip_fp8_e5m2 v{};
        std::memcpy(&v, raw + i, 1);
        return float(v);
    }
    }
    return 0.f;
}

struct GemmCase
{
    Layer                            layer{};
    DType                            dtype{};
    hipblasLtMatmulDesc_t            op{};
    hipblasLtMatrixLayout_t          a{}, b{}, c{}, d{};
    // Cluster and non-cluster candidates are kept separate so score_row can time
    // the best of each. hipBLASLt never routes to CD>1 on this stack, so scoring
    // only the top heuristic would give the suite zero cluster coverage.
    std::vector<hipblasLtMatmulHeuristicResult_t> cluster_candidates;
    std::vector<hipblasLtMatmulHeuristicResult_t> baseline_candidates;
    bool                             dtype_cluster_available = false;
    float                            alpha             = 1.f;
    std::string                      default_name;

    GemmCase() = default;
    GemmCase(const GemmCase&)            = delete;
    GemmCase& operator=(const GemmCase&) = delete;
    GemmCase(GemmCase&& o) noexcept
        : layer(std::move(o.layer))
        , dtype(o.dtype)
        , op(o.op)
        , a(o.a)
        , b(o.b)
        , c(o.c)
        , d(o.d)
        , cluster_candidates(std::move(o.cluster_candidates))
        , baseline_candidates(std::move(o.baseline_candidates))
        , dtype_cluster_available(o.dtype_cluster_available)
        , alpha(o.alpha)
        , default_name(std::move(o.default_name))
    {
        o.op = nullptr;
        o.a = o.b = o.c = o.d = nullptr;
    }
    ~GemmCase()
    {
        if(a)
            hipblasLtMatrixLayoutDestroy(a);
        if(b)
            hipblasLtMatrixLayoutDestroy(b);
        if(c)
            hipblasLtMatrixLayoutDestroy(c);
        if(d)
            hipblasLtMatrixLayoutDestroy(d);
        if(op)
            hipblasLtMatmulDescDestroy(op);
    }
};

GemmCase build_case(hipblasLtHandle_t handle, const Layer& layer, DType dtype, const Options& opt)
{
    GemmCase gemm;
    gemm.layer = layer;
    gemm.dtype = dtype;
    gemm.alpha = 1.f / static_cast<float>(layer.k);
    const hipDataType dt = hip_type(dtype);

    BLAS_CHECK(hipblasLtMatmulDescCreate(&gemm.op, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    const hipblasOperation_t trans_a = HIPBLAS_OP_T, trans_b = HIPBLAS_OP_N;
    BLAS_CHECK(hipblasLtMatmulDescSetAttribute(
        gemm.op, HIPBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
    BLAS_CHECK(hipblasLtMatmulDescSetAttribute(
        gemm.op, HIPBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));
    // TN: A is physically K x M. All-ones inputs scaled by alpha=1/K give D[i] == 1.
    BLAS_CHECK(hipblasLtMatrixLayoutCreate(&gemm.a, dt, layer.k, layer.m, layer.k));
    BLAS_CHECK(hipblasLtMatrixLayoutCreate(&gemm.b, dt, layer.k, layer.n, layer.k));
    BLAS_CHECK(hipblasLtMatrixLayoutCreate(&gemm.c, dt, layer.m, layer.n, layer.m));
    BLAS_CHECK(hipblasLtMatrixLayoutCreate(&gemm.d, dt, layer.m, layer.n, layer.m));

    hipblasLtMatmulPreference_t pref{};
    BLAS_CHECK(hipblasLtMatmulPreferenceCreate(&pref));
    uint64_t workspace = opt.workspace_bytes;
    BLAS_CHECK(hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace, sizeof(workspace)));

    const int wanted = std::max(1, opt.algo_count);
    std::vector<hipblasLtMatmulHeuristicResult_t> heur(static_cast<size_t>(wanted));
    int                                           found = 0;
    const hipblasStatus_t                         hs    = hipblasLtMatmulAlgoGetHeuristic(
        handle, gemm.op, gemm.a, gemm.b, gemm.c, gemm.d, pref, wanted, heur.data(), &found);
    hipblasLtMatmulPreferenceDestroy(pref);
    if(hs != HIPBLAS_STATUS_SUCCESS || found == 0)
        throw SetupError(std::string(layer.name) + "/" + dtype_name(dtype)
                         + ": hipBLASLt returned no algorithm");

    gemm.default_name = hipblaslt_ext::getSolutionNameFromAlgo(handle, heur[0].algo);

    const float alpha = gemm.alpha, beta = 0.f;
    auto        usable = [&](hipblasLtMatmulHeuristicResult_t& candidate) {
        size_t needed = 0;
        return hipblaslt_ext::matmulIsAlgoSupported(handle, gemm.op, &alpha, gemm.a, gemm.b, &beta,
                                                    gemm.c, gemm.d, candidate.algo, needed)
                   == HIPBLAS_STATUS_SUCCESS
               && needed <= opt.workspace_bytes;
    };

    auto consider = [&](hipblasLtMatmulHeuristicResult_t& candidate) {
        const auto name = hipblaslt_ext::getSolutionNameFromAlgo(handle, candidate.algo);
        if(cluster_kernel_name(name))
        {
            gemm.dtype_cluster_available = true;
            if(gemm.cluster_candidates.size() < kMaxCandidates && tile_compatible(layer, name)
               && usable(candidate))
                gemm.cluster_candidates.push_back(candidate);
        }
        else if(gemm.baseline_candidates.size() < kMaxCandidates && usable(candidate))
            gemm.baseline_candidates.push_back(candidate);
    };

    for(int i = 0; i < found; ++i)
        consider(heur[static_cast<size_t>(i)]);

    std::vector<hipblasLtMatmulHeuristicResult_t> all;
    const bool have_all = hipblaslt_ext::getAllAlgos(handle,
                                                     hipblaslt_ext::GemmType::HIPBLASLT_GEMM,
                                                     HIPBLAS_OP_T,
                                                     HIPBLAS_OP_N,
                                                     dt,
                                                     dt,
                                                     dt,
                                                     dt,
                                                     HIPBLAS_COMPUTE_32F,
                                                     all)
                          == HIPBLAS_STATUS_SUCCESS;
    if(have_all)
        for(auto& candidate : all)
        {
            consider(candidate);
            if(gemm.dtype_cluster_available && gemm.cluster_candidates.size() >= kMaxCandidates
               && gemm.baseline_candidates.size() >= kMaxCandidates)
                break;
        }

    if(gemm.cluster_candidates.empty() && gemm.baseline_candidates.empty())
        throw SetupError(std::string(layer.name) + "/" + dtype_name(dtype)
                         + ": no usable hipBLASLt algorithm");
    return gemm;
}

struct RowResult
{
    std::string layer, dtype, device, solution, reference, default_sol, status_note;
    std::string status = "PASS_FALLBACK";
    int64_t     m = 0, n = 0, k = 0;
    bool        cluster = false, has_reference = false, require_cluster = true;
    bool        dtype_cluster_available = false;
    double      max_abs_error = 0, max_ref_diff = 0;
    double      perf_ratio = -1.0, cluster_ms = 0, baseline_ms = 0;
    bool        nan_inf = false;
};

struct Report
{
    bool                     passed = true;
    bool                     setup  = false;
    std::vector<std::string> reasons;
    std::vector<std::string> notes;
    std::vector<RowResult>   rows;
};

void fail_product(Report& report, const std::string& reason)
{
    report.passed = false;
    report.reasons.push_back(reason);
}

void fail_setup(Report& report, const std::string& reason)
{
    report.passed = false;
    report.setup  = true;
    report.reasons.push_back(std::string("SETUP ERROR: ") + reason);
}

void add_note(Report& report, const std::string& note)
{
    if(std::find(report.notes.begin(), report.notes.end(), note) == report.notes.end())
        report.notes.push_back(note);
}

std::string report_status(const Report& report)
{
    if(!report.passed)
        return "FAIL";
    if(std::any_of(report.rows.begin(), report.rows.end(),
                   [](const RowResult& row) { return row.status == "BLOCKED_LIB_GATE"; }))
        return "BLOCKED_LIB_GATE";
    if(std::any_of(report.rows.begin(), report.rows.end(),
                   [](const RowResult& row) { return row.status == "PASS_FALLBACK"; }))
        return "PASS_FALLBACK";
    return "PASS";
}

double time_path(hipblasLtHandle_t                  handle,
                 const GemmCase&                    gemm,
                 const hipblasLtMatmulAlgo_t&       algo,
                 void*                              A,
                 void*                              B,
                 void*                              D,
                 void*                              workspace,
                 size_t                             workspace_bytes,
                 int                                launches)
{
    const float alpha = gemm.alpha, beta = 0.f;
    auto        launch = [&]() {
        return hipblasLtMatmul(handle,
                               gemm.op,
                               &alpha,
                               A,
                               gemm.a,
                               B,
                               gemm.b,
                               &beta,
                               D,
                               gemm.c,
                               D,
                               gemm.d,
                               &algo,
                               workspace,
                               workspace_bytes,
                               nullptr);
    };
    BLAS_CHECK(launch());
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t start{}, stop{};
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    HIP_CHECK(hipEventRecord(start, nullptr));
    for(int i = 0; i < launches; ++i)
        BLAS_CHECK(launch());
    HIP_CHECK(hipEventRecord(stop, nullptr));
    HIP_CHECK(hipEventSynchronize(stop));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
    HIP_CHECK(hipEventDestroy(start));
    HIP_CHECK(hipEventDestroy(stop));
    return static_cast<double>(ms);
}

void score_row(hipblasLtHandle_t handle,
               const GemmCase&   gemm,
               const Options&    opt,
               int               device,
               Report&           report)
{
    const Layer& layer = gemm.layer;
    const size_t es    = elem_bytes(gemm.dtype);
    const size_t a_n   = static_cast<size_t>(layer.k) * layer.m;
    const size_t b_n   = static_cast<size_t>(layer.k) * layer.n;
    const size_t d_n   = static_cast<size_t>(layer.m) * layer.n;

    DeviceBuffer A(a_n * es), B(b_n * es), D(d_n * es), workspace(opt.workspace_bytes);
    launch_fill(A.ptr, a_n, gemm.dtype);
    launch_fill(B.ptr, b_n, gemm.dtype);
    HIP_CHECK(hipDeviceSynchronize());

    auto warm = [&](hipblasLtMatmulAlgo_t& algo) {
        const float alpha = gemm.alpha, beta = 0.f;
        for(int i = 0; i < opt.warmup; ++i)
            BLAS_CHECK(hipblasLtMatmul(handle, gemm.op, &alpha, A.ptr, gemm.a, B.ptr, gemm.b, &beta,
                                       D.ptr, gemm.c, D.ptr, gemm.d, &algo, workspace.ptr,
                                       opt.workspace_bytes, nullptr));
        HIP_CHECK(hipDeviceSynchronize());
    };

    // Short probe to rank candidates, so the reported ratio compares the best
    // cluster kernel against the best non-cluster kernel rather than an
    // arbitrary pair.
    const int probe = std::max(1, opt.launches / 8);
    auto      pick_fastest
        = [&](const std::vector<hipblasLtMatmulHeuristicResult_t>& candidates,
              hipblasLtMatmulAlgo_t&                              winner) {
              double best = -1;
              for(const auto& candidate : candidates)
              {
                  hipblasLtMatmulAlgo_t algo = candidate.algo;
                  warm(algo);
                  const double ms = time_path(handle, gemm, algo, A.ptr, B.ptr, D.ptr,
                                              workspace.ptr, opt.workspace_bytes, probe);
                  if(best < 0 || ms < best)
                  {
                      best   = ms;
                      winner = algo;
                  }
              }
              return best >= 0;
          };

    hipblasLtMatmulAlgo_t cluster_algo{}, baseline_algo{};
    const bool have_cluster  = pick_fastest(gemm.cluster_candidates, cluster_algo);
    const bool have_baseline = pick_fastest(gemm.baseline_candidates, baseline_algo);

    hipblasLtMatmulAlgo_t active_algo = have_cluster ? cluster_algo : baseline_algo;
    warm(active_algo);
    const double cluster_ms = time_path(handle, gemm, active_algo, A.ptr, B.ptr, D.ptr,
                                        workspace.ptr, opt.workspace_bytes, opt.launches);

    std::vector<std::uint8_t> cluster_out(d_n * es);
    HIP_CHECK(hipMemcpyAsync(cluster_out.data(), D.ptr, cluster_out.size(), hipMemcpyDeviceToHost,
                             nullptr));
    HIP_CHECK(hipDeviceSynchronize());

    RowResult row;
    row.layer           = layer.name;
    row.dtype           = dtype_name(gemm.dtype);
    row.device          = std::to_string(device);
    row.m               = layer.m;
    row.n               = layer.n;
    row.k               = layer.k;
    row.solution        = hipblaslt_ext::getSolutionNameFromAlgo(handle, active_algo);
    row.default_sol     = gemm.default_name;
    row.cluster         = have_cluster;
    // A baseline is only meaningful as the control arm of a cluster comparison.
    row.has_reference = have_cluster && have_baseline;
    if(row.has_reference)
        row.reference = hipblaslt_ext::getSolutionNameFromAlgo(handle, baseline_algo);
    row.require_cluster = layer.require_cluster;
    row.dtype_cluster_available = gemm.dtype_cluster_available;
    row.cluster_ms      = cluster_ms;

    const double expected = kExpected;
    const double tol      = output_tolerance(gemm.dtype);
    for(size_t i = 0; i < d_n; ++i)
    {
        const float v = load_f32(cluster_out.data(), gemm.dtype, i);
        if(!std::isfinite(v))
            row.nan_inf = true;
        row.max_abs_error
            = std::max(row.max_abs_error, std::abs(static_cast<double>(v) - expected));
    }

    if(row.has_reference)
    {
        warm(baseline_algo);
        row.baseline_ms = time_path(handle, gemm, baseline_algo, A.ptr, B.ptr, D.ptr, workspace.ptr,
                                    opt.workspace_bytes, opt.launches);
        std::vector<std::uint8_t> ref_out(d_n * es);
        HIP_CHECK(hipMemcpyAsync(ref_out.data(), D.ptr, ref_out.size(), hipMemcpyDeviceToHost,
                                 nullptr));
        HIP_CHECK(hipDeviceSynchronize());
        for(size_t i = 0; i < d_n; ++i)
        {
            const float a = load_f32(cluster_out.data(), gemm.dtype, i);
            const float b = load_f32(ref_out.data(), gemm.dtype, i);
            if(!std::isfinite(a) || !std::isfinite(b))
                row.nan_inf = true;
            row.max_ref_diff = std::max(
                row.max_ref_diff, std::abs(static_cast<double>(a) - static_cast<double>(b)));
        }
        if(row.cluster_ms > 0)
            row.perf_ratio = row.baseline_ms / row.cluster_ms;
    }

    const std::string tag = layer.name + "/" + row.dtype + "@gpu" + row.device;
    const bool numeric_failure
        = row.nan_inf || row.max_abs_error > tol || row.max_ref_diff > tol;
    const bool perf_failure = row.cluster && row.has_reference && row.perf_ratio >= 0
                              && row.perf_ratio < opt.perf_ratio_min;

    if(row.nan_inf)
        fail_product(report, tag + ": NaN/Inf in GEMM output");
    if(row.max_abs_error > tol)
        fail_product(report,
                     tag + ": ground-truth error " + std::to_string(row.max_abs_error) + " exceeds "
                         + std::to_string(tol));
    if(row.max_ref_diff > tol)
        fail_product(report,
                     tag + ": cluster-reference delta " + std::to_string(row.max_ref_diff)
                         + " exceeds " + std::to_string(tol));
    if(perf_failure)
        fail_product(report,
                     tag + ": R_perf " + std::to_string(row.perf_ratio) + " < "
                         + std::to_string(opt.perf_ratio_min));

    if(numeric_failure || perf_failure)
        row.status = "FAIL";
    else if(!gemm.dtype_cluster_available)
    {
        row.status      = "BLOCKED_LIB_GATE";
        row.status_note = "No CD>1 kernel in Tensile library for " + row.dtype;
        add_note(report, "INFO: " + row.status_note);
    }
    else if(row.cluster)
        row.status = "PASS";
    else
    {
        row.status      = "PASS_FALLBACK";
        row.status_note = "No cluster kernel is tile-compatible with this shape; CD1_1 validated";
    }

    std::cout << "[ROW] " << tag << " MxNxK=" << row.m << "x" << row.n << "x" << row.k
              << " status=" << row.status << " cluster=" << (row.cluster ? "yes" : "no")
              << " sol=" << short_solution(row.solution)
              << " ref=" << short_solution(row.reference) << " abs_err=" << std::scientific
              << std::setprecision(3) << row.max_abs_error << " ref_diff=" << row.max_ref_diff;
    if(row.perf_ratio >= 0)
        std::cout << " R_perf=" << std::fixed << std::setprecision(4) << row.perf_ratio;
    else
        std::cout << " R_perf=N/A";
    if(!row.status_note.empty())
        std::cout << " note=\"" << row.status_note << '"';
    std::cout << '\n';

    report.rows.push_back(std::move(row));
}

void write_report(const Options& opt, const Workload& wl, const Report& report, int devices_used)
{
    std::ofstream out(opt.report);
    if(!out)
        throw SetupError("cannot write report: " + opt.report);
    out << std::boolalpha << std::setprecision(8);
    out << "{\n"
        << "  \"test_name\": \"" << kTestName << "\",\n"
        << "  \"subtest\": \"" << json_escape(wl.id) << "\",\n"
        << "  \"framework\": \"" << json_escape(wl.framework) << "\",\n"
        << "  \"model\": \"" << json_escape(wl.model) << "\",\n"
        << "  \"model_scale\": \"" << json_escape(wl.model_scale) << "\",\n"
        << "  \"topology\": \"" << json_escape(opt.topology.id) << "\",\n"
        << "  \"nodes\": " << opt.topology.nodes << ",\n"
        << "  \"gpus_per_node\": " << opt.topology.gpus_per_node << ",\n"
        << "  \"th6_switch\": " << opt.topology.th6_switch << ",\n"
        << "  \"ai_nic\": " << opt.ai_nic << ",\n"
        << "  \"devices_used\": " << devices_used << ",\n"
        << "  \"status\": \"" << report_status(report) << "\",\n"
        << "  \"passed\": " << report.passed << ",\n"
        << "  \"setup_error\": " << report.setup << ",\n"
        << "  \"reasons\": [";
    for(size_t i = 0; i < report.reasons.size(); ++i)
        out << (i ? ", " : "") << '"' << json_escape(report.reasons[i]) << '"';
    out << "],\n  \"notes\": [";
    for(size_t i = 0; i < report.notes.size(); ++i)
        out << (i ? ", " : "") << '"' << json_escape(report.notes[i]) << '"';
    out << "],\n  \"rows\": [\n";
    for(size_t i = 0; i < report.rows.size(); ++i)
    {
        const auto& r = report.rows[i];
        out << "    {\"layer\": \"" << json_escape(r.layer) << "\""
            << ", \"dtype\": \"" << json_escape(r.dtype) << "\""
            << ", \"device\": " << r.device
            << ", \"m\": " << r.m << ", \"n\": " << r.n << ", \"k\": " << r.k
            << ", \"status\": \"" << r.status << "\""
            << ", \"cluster\": " << (r.cluster ? "true" : "false")
            << ", \"dtype_cluster_available\": "
            << (r.dtype_cluster_available ? "true" : "false")
            << ", \"status_note\": \"" << json_escape(r.status_note) << "\""
            << ", \"max_abs_error\": " << r.max_abs_error
            << ", \"max_ref_diff\": " << r.max_ref_diff
            << ", \"perf_ratio\": " << r.perf_ratio
            << ", \"cluster_ms\": " << r.cluster_ms
            << ", \"baseline_ms\": " << r.baseline_ms
            << ", \"solution\": \"" << json_escape(short_solution(r.solution)) << "\""
            << ", \"reference\": \"" << json_escape(short_solution(r.reference)) << "\"}"
            << (i + 1 == report.rows.size() ? "\n" : ",\n");
    }
    out << "  ]\n}\n";
}

} // namespace

int main(int argc, char** argv)
try
{
    quiet_tensile_logs();
    Options opt = parse_args(argc, argv);
    if(opt.list_topologies)
    {
        for(const auto& topo : topology_catalog())
            std::cout << topo.id << "  nodes=" << topo.nodes
                      << " gpus_per_node=" << topo.gpus_per_node
                      << " required_gpus=" << topo.required_gpus
                      << " th6_switch=" << (topo.th6_switch ? "yes" : "no")
                      << "  " << topo.description << '\n';
        if(!opt.list_only)
            return 0;
    }
    if(opt.list_only)
    {
        for(const auto& id : subtest_ids())
            std::cout << id << '\n';
        return 0;
    }
    if(opt.subtest.empty())
        throw SetupError("missing --subtest");

    const Workload wl = catalog(opt.subtest);

    int devices = 0;
    HIP_CHECK(hipGetDeviceCount(&devices));
    if(devices < 1)
        throw SetupError("no HIP GPU visible");
    HIP_CHECK(hipSetDevice(0));
    hipDeviceProp_t props{};
    HIP_CHECK(hipGetDeviceProperties(&props, 0));
    configure_tensile_libpath(props);

    Report report;
    int    devices_used = opt.topology.required_gpus;
    if(devices >= opt.topology.required_gpus)
        devices_used = opt.topology.required_gpus;
    else if(opt.allow_partial_topology)
        devices_used = devices;
    else
        throw SetupError(opt.topology.id + " needs " + std::to_string(opt.topology.required_gpus)
                         + " visible GPUs, found " + std::to_string(devices)
                         + " (use --topology 1P4G on a 4-GPU node, or pass "
                           "--allow-partial-topology)");

    std::cout << "[FLOW] subtest=" << wl.id << " framework=" << wl.framework
              << " model=" << wl.model << " model_scale=" << wl.model_scale
              << " topology=" << opt.topology.id
              << " nodes=" << opt.topology.nodes
              << " th6=" << (opt.topology.th6_switch ? "yes" : "no")
              << " ai_nic=" << (opt.ai_nic ? "yes" : "no")
              << " gpus=" << devices_used << '/' << devices << '\n';

    for(int gpu = 0; gpu < devices_used; ++gpu)
    {
        HIP_CHECK(hipSetDevice(gpu));
        BlasLtHandle blas;
        for(DType dtype : wl.dtypes)
        {
            for(const auto& layer : wl.layers)
            {
                try
                {
                    GemmCase gemm = build_case(blas.value, layer, dtype, opt);
                    score_row(blas.value, gemm, opt, gpu, report);
                }
                catch(const SetupError& e)
                {
                    fail_setup(report, e.what());
                }
                if(report.setup)
                    break;
            }
            if(report.setup)
                break;
        }
        HIP_CHECK(hipDeviceSynchronize());
        if(report.setup)
            break;
    }

    if(report.rows.empty() && report.passed)
        fail_setup(report, "no GEMM rows executed");

    write_report(opt, wl, report, devices_used);

    const std::string verdict = report_status(report);
    std::cout << "[" << verdict << "] " << kTestName << "/" << wl.id << '\n';
    if(report.reasons.empty())
        std::cout << "Error : none\n";
    else
        std::cout << "Error : " << report.reasons.front()
                  << (report.reasons.size() > 1 ? "; ..." : "") << '\n';
    if(!report.notes.empty())
        std::cout << "Info : " << report.notes.front()
                  << (report.notes.size() > 1 ? "; ..." : "") << '\n';

    if(report.passed)
        return 0;
    return report.setup ? 2 : 1;
}
catch(const std::exception& error)
{
    std::string name = "setup";
    for(int i = 1; i + 1 < argc; ++i)
        if(std::string(argv[i]) == "--subtest")
            name = argv[i + 1];
    std::cout << "[FAIL] " << kTestName << "/" << name << '\n';
    std::cout << "Error : SETUP ERROR: " << error.what() << '\n';
    std::cerr << "SETUP ERROR: " << error.what() << '\n';
    return 2;
}

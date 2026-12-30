// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "worker.hpp"

#include "hip_check.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kTile = 16;
constexpr int kGemmN = 1024;
constexpr int kStreams = 16;
constexpr std::size_t kBandwidthCount = 8ull * 1024ull * 1024ull;
constexpr float kTriadScalar = 2.0f;
constexpr int kGemmSamples = 8;
constexpr int kBandwidthSamples = 40;

struct DeviceBuffer {
  void* ptr = nullptr;
  explicit DeviceBuffer(std::size_t bytes) { HIP_CHECK(hipMalloc(&ptr, bytes)); }
  ~DeviceBuffer() {
    if (ptr != nullptr) {
      const hipError_t status = hipFree(ptr);
      if (status != hipSuccess) {
        std::fprintf(stderr, "hipFree failed: %s\n", hipGetErrorString(status));
      }
      ptr = nullptr;
    }
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  template <typename T>
  T* as() const {
    return static_cast<T*>(ptr);
  }
};

struct StreamHandle {
  hipStream_t stream = nullptr;
  StreamHandle() { HIP_CHECK(hipStreamCreate(&stream)); }
  ~StreamHandle() {
    if (stream != nullptr) {
      const hipError_t status = hipStreamDestroy(stream);
      if (status != hipSuccess) {
        std::fprintf(stderr, "hipStreamDestroy failed: %s\n", hipGetErrorString(status));
      }
      stream = nullptr;
    }
  }
  StreamHandle(const StreamHandle&) = delete;
  StreamHandle& operator=(const StreamHandle&) = delete;
};

struct EventHandle {
  hipEvent_t event = nullptr;
  EventHandle() { HIP_CHECK(hipEventCreate(&event)); }
  ~EventHandle() {
    if (event != nullptr) {
      const hipError_t status = hipEventDestroy(event);
      if (status != hipSuccess) {
        std::fprintf(stderr, "hipEventDestroy failed: %s\n", hipGetErrorString(status));
      }
      event = nullptr;
    }
  }
  EventHandle(const EventHandle&) = delete;
  EventHandle& operator=(const EventHandle&) = delete;
};

__global__ void init_matrix_kernel(float* matrix, int n, int series) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (row >= n || col >= n) {
    return;
  }
  const int index = row * n + col;
  const float value =
      series == 0 ? (static_cast<float>(index % 13) - 6.0f) * 0.001f
                  : (static_cast<float>(index % 7) - 3.0f) * 0.001f;
  matrix[index] = value;
}

__global__ void sgemm_kernel(const float* __restrict__ a, const float* __restrict__ b,
                             float* __restrict__ c, int n) {
  __shared__ float tile_a[kTile][kTile];
  __shared__ float tile_b[kTile][kTile];
  const int col = blockIdx.x * kTile + threadIdx.x;
  const int row = blockIdx.y * kTile + threadIdx.y;
  float acc = 0.0f;
  for (int tile = 0; tile < n; tile += kTile) {
    tile_a[threadIdx.y][threadIdx.x] = a[row * n + (tile + threadIdx.x)];
    tile_b[threadIdx.y][threadIdx.x] = b[(tile + threadIdx.y) * n + col];
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kTile; ++k) {
      acc = fmaf(tile_a[threadIdx.y][k], tile_b[k][threadIdx.x], acc);
    }
    __syncthreads();
  }
  c[row * n + col] = acc;
}

__global__ void init_bandwidth_kernel(float* a, float* b, std::size_t n) {
  const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= n) {
    return;
  }
  a[index] = static_cast<float>(index % 17) * 0.25f;
  b[index] = static_cast<float>(index % 5) * 0.5f;
}

__global__ void triad_kernel(const float* __restrict__ a, const float* __restrict__ b,
                             float* __restrict__ c, std::size_t n, float scalar) {
  const std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < n) {
    c[index] = fmaf(scalar, b[index], a[index]);
  }
}

__device__ void domain_grid_sync(int* arrived, int* epoch, int blocks) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    const int ticket = atomicAdd(arrived, 1);
    if (ticket == blocks - 1) {
      atomicExch(arrived, 0);
      __threadfence();
      atomicAdd(epoch, 1);
    } else {
      const int seen = atomicAdd(epoch, 0);
      while (atomicAdd(epoch, 0) == seen) {
      }
      __threadfence();
    }
  }
  __syncthreads();
}

// One resident block per CU of this DPX partition only. Block 0 waits on release so the parent
// can read per-XCD MES state while this cooperative queue is still mapped.
__global__ void dpx_partition_sync_kernel(int* flags, int* arrived, int* epoch, int* release, int blocks) {
  if (threadIdx.x == 0) {
    flags[blockIdx.x] = 1;
  }
  domain_grid_sync(arrived, epoch, blocks);
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    while (atomicAdd(release, 0) == 0) {
    }
  }
  domain_grid_sync(arrived, epoch, blocks);
  if (threadIdx.x == 0) {
    int sum = 0;
    for (int i = 0; i < blocks; ++i) {
      sum += flags[i];
    }
    flags[blocks + blockIdx.x] = sum;
  }
}

float matrix_element(int row, int col, int n, int series) {
  const int index = row * n + col;
  return series == 0 ? (static_cast<float>(index % 13) - 6.0f) * 0.001f
                     : (static_cast<float>(index % 7) - 3.0f) * 0.001f;
}

float gemm_reference(int row, int col, int n) {
  float acc = 0.0f;
  for (int k = 0; k < n; ++k) {
    acc = std::fmaf(matrix_element(row, k, n, 0), matrix_element(k, col, n, 1), acc);
  }
  return acc;
}

float bandwidth_reference(std::size_t index) {
  const float a = static_cast<float>(index % 17) * 0.25f;
  const float b = static_cast<float>(index % 5) * 0.5f;
  return std::fmaf(kTriadScalar, b, a);
}

void launch_gemm(float* a, float* b, float* c, hipStream_t stream) {
  const dim3 block(kTile, kTile);
  const dim3 grid(kGemmN / kTile, kGemmN / kTile);
  sgemm_kernel<<<grid, block, 0, stream>>>(a, b, c, kGemmN);
  HIP_CHECK(hipGetLastError());
}

void launch_triad(float* a, float* b, float* c, hipStream_t stream) {
  constexpr int kBlock = 256;
  const int grid = static_cast<int>((kBandwidthCount + kBlock - 1) / kBlock);
  triad_kernel<<<grid, kBlock, 0, stream>>>(a, b, c, kBandwidthCount, kTriadScalar);
  HIP_CHECK(hipGetLastError());
}

int verify_outputs(const std::vector<float*>& gemm_out, const std::vector<float*>& bandwidth_out,
                   hipStream_t stream, double* max_abs_error) {
  const int rows[] = {0, 1, kGemmN / 2, kGemmN - 1};
  const int cols[] = {0, kGemmN - 1, kGemmN / 3, kGemmN - 1};
  int errors = 0;
  for (float* buffer : gemm_out) {
    for (int sample = 0; sample < 4; ++sample) {
      float got = 0.0f;
      const std::size_t offset =
          static_cast<std::size_t>(rows[sample] * kGemmN + cols[sample]);
      HIP_CHECK(hipMemcpyAsync(&got, buffer + offset, sizeof(float), hipMemcpyDeviceToHost, stream));
      HIP_CHECK(hipStreamSynchronize(stream));
      if (!std::isfinite(got)) {
        ++errors;
        continue;
      }
      const float ref = gemm_reference(rows[sample], cols[sample], kGemmN);
      const double abs_error = std::fabs(static_cast<double>(got) - static_cast<double>(ref));
      *max_abs_error = std::max(*max_abs_error, abs_error);
      const double limit = 1e-4 + 1e-3 * std::fabs(static_cast<double>(ref));
      if (abs_error > limit) {
        ++errors;
      }
    }
  }

  const std::size_t indexes[] = {0, 1, kBandwidthCount / 2, kBandwidthCount - 1};
  for (float* buffer : bandwidth_out) {
    for (std::size_t index : indexes) {
      float got = 0.0f;
      HIP_CHECK(hipMemcpyAsync(&got, buffer + index, sizeof(float), hipMemcpyDeviceToHost, stream));
      HIP_CHECK(hipStreamSynchronize(stream));
      if (!std::isfinite(got)) {
        ++errors;
        continue;
      }
      const float ref = bandwidth_reference(index);
      const double abs_error = std::fabs(static_cast<double>(got) - static_cast<double>(ref));
      *max_abs_error = std::max(*max_abs_error, abs_error);
      if (abs_error > 0.0) {
        ++errors;
      }
    }
  }
  return errors;
}

struct WorkerResult {
  int gpu_index = -1;
  int device_count = 0;
  int multiprocessor_count = 0;
  int iterations = 0;
  int verification_errors = 0;
  int streams = kStreams;
  int domain_sync = 0;
  int domain_blocks = 0;
  double gemm_gflops = 0.0;
  double bandwidth_gbs = 0.0;
  double max_abs_error = 0.0;
  bool ok = false;
  std::string error;
  std::string pci;
};

void write_result(const std::string& path, const WorkerResult& result) {
  if (path.empty()) {
    return;
  }
  std::ofstream output(path);
  if (!output) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    return;
  }
  output << std::fixed << std::setprecision(3);
  output << "ok=" << (result.ok ? 1 : 0) << "\n";
  output << "gpu_index=" << result.gpu_index << "\n";
  output << "device_count=" << result.device_count << "\n";
  output << "multiprocessor_count=" << result.multiprocessor_count << "\n";
  output << "iterations=" << result.iterations << "\n";
  output << "verification_errors=" << result.verification_errors << "\n";
  output << "streams=" << result.streams << "\n";
  output << "domain_sync=" << result.domain_sync << "\n";
  output << "domain_blocks=" << result.domain_blocks << "\n";
  output << "gemm_gflops=" << result.gemm_gflops << "\n";
  output << "bandwidth_gbs=" << result.bandwidth_gbs << "\n";
  output << "max_abs_error=" << std::setprecision(8) << result.max_abs_error << "\n";
  output << "pci=" << result.pci << "\n";
  output << "error=" << result.error << "\n";
}

std::string require_arg(int argc, char** argv, int* index, const std::string& flag) {
  if (*index + 1 >= argc) {
    throw std::runtime_error(flag + " requires a value");
  }
  *index += 1;
  return argv[*index];
}

}  // namespace

int run_worker(int argc, char** argv) {
  int gpu_index = -1;
  int duration_sec = 60;
  int hold_sec = 20;
  int expected_cus = 0;
  std::string result_path;
  std::string ready_path;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--worker") {
      continue;
    }
    if (arg == "--gpu-index") {
      gpu_index = std::stoi(require_arg(argc, argv, &i, arg));
    } else if (arg == "--duration-sec") {
      duration_sec = std::stoi(require_arg(argc, argv, &i, arg));
    } else if (arg == "--hold-sec") {
      hold_sec = std::stoi(require_arg(argc, argv, &i, arg));
    } else if (arg == "--cus-per-node") {
      expected_cus = std::stoi(require_arg(argc, argv, &i, arg));
    } else if (arg == "--result") {
      result_path = require_arg(argc, argv, &i, arg);
    } else if (arg == "--ready") {
      ready_path = require_arg(argc, argv, &i, arg);
    } else if (arg == "--log-dir") {
      require_arg(argc, argv, &i, arg);
    } else {
      throw std::runtime_error("unknown worker argument " + arg);
    }
  }

  WorkerResult result;
  result.gpu_index = gpu_index;
  try {
    if (gpu_index < 0 || duration_sec <= 0 || expected_cus <= 0) {
      throw std::runtime_error("worker requires --gpu-index, --duration-sec, and --cus-per-node");
    }

    HIP_CHECK(hipGetDeviceCount(&result.device_count));
    if (result.device_count != 1) {
      throw std::runtime_error("HIP_VISIBLE_DEVICES binding saw " +
                               std::to_string(result.device_count) + " devices, expected 1");
    }
    HIP_CHECK(hipSetDevice(0));
    hipDeviceProp_t props{};
    HIP_CHECK(hipGetDeviceProperties(&props, 0));
    result.multiprocessor_count = props.multiProcessorCount;
    {
      std::ostringstream pci;
      pci << std::hex << std::setfill('0') << std::setw(4) << props.pciDomainID << ":" << std::setw(2)
          << props.pciBusID << ":" << std::setw(2) << props.pciDeviceID << ".0";
      result.pci = pci.str();
    }
    std::cout << "gpu " << gpu_index << " name " << props.name << " pci " << result.pci
              << " multiprocessors " << result.multiprocessor_count << " global_mem_bytes "
              << props.totalGlobalMem << std::endl;

    const auto matrix_a =
        std::make_unique<DeviceBuffer>(static_cast<std::size_t>(kGemmN) * kGemmN * sizeof(float));
    const auto matrix_b =
        std::make_unique<DeviceBuffer>(static_cast<std::size_t>(kGemmN) * kGemmN * sizeof(float));
    std::vector<std::unique_ptr<DeviceBuffer>> gemm_storage;
    std::vector<float*> gemm_out;
    for (int stream = 0; stream < kStreams; ++stream) {
      gemm_storage.push_back(std::make_unique<DeviceBuffer>(static_cast<std::size_t>(kGemmN) * kGemmN *
                                                            sizeof(float)));
      gemm_out.push_back(gemm_storage.back()->as<float>());
    }
    const auto bandwidth_a = std::make_unique<DeviceBuffer>(kBandwidthCount * sizeof(float));
    const auto bandwidth_b = std::make_unique<DeviceBuffer>(kBandwidthCount * sizeof(float));
    std::vector<std::unique_ptr<DeviceBuffer>> bandwidth_storage;
    std::vector<float*> bandwidth_out;
    for (int stream = 0; stream < kStreams; ++stream) {
      bandwidth_storage.push_back(std::make_unique<DeviceBuffer>(kBandwidthCount * sizeof(float)));
      bandwidth_out.push_back(bandwidth_storage.back()->as<float>());
    }

    std::vector<std::unique_ptr<StreamHandle>> streams;
    for (int stream = 0; stream < kStreams; ++stream) {
      streams.push_back(std::make_unique<StreamHandle>());
    }

    int cooperative = 0;
    HIP_CHECK(hipDeviceGetAttribute(&cooperative, hipDeviceAttributeCooperativeLaunch, 0));
    if (cooperative == 0) {
      throw std::runtime_error("device does not support cooperative launch on the DPX partition");
    }
    constexpr int kDomainThreads = 256;
    int blocks_per_cu = 0;
    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_cu, dpx_partition_sync_kernel,
                                                           kDomainThreads, 0));
    if (blocks_per_cu < 1) {
      throw std::runtime_error("DPX partition kernel cannot keep one block resident per CU");
    }
    result.domain_blocks = result.multiprocessor_count;
    auto domain_flags =
        std::make_unique<DeviceBuffer>(static_cast<std::size_t>(result.domain_blocks) * 2 * sizeof(int));
    auto domain_arrived = std::make_unique<DeviceBuffer>(sizeof(int));
    auto domain_epoch = std::make_unique<DeviceBuffer>(sizeof(int));
    auto domain_release = std::make_unique<DeviceBuffer>(sizeof(int));
    HIP_CHECK(hipMemsetAsync(domain_flags->ptr, 0,
                             static_cast<std::size_t>(result.domain_blocks) * 2 * sizeof(int),
                             streams[0]->stream));
    HIP_CHECK(hipMemsetAsync(domain_arrived->ptr, 0, sizeof(int), streams[0]->stream));
    HIP_CHECK(hipMemsetAsync(domain_epoch->ptr, 0, sizeof(int), streams[0]->stream));
    HIP_CHECK(hipMemsetAsync(domain_release->ptr, 0, sizeof(int), streams[0]->stream));

    int* flag_ptr = domain_flags->as<int>();
    int* arrived_ptr = domain_arrived->as<int>();
    int* epoch_ptr = domain_epoch->as<int>();
    int* release_ptr = domain_release->as<int>();
    void* domain_args[] = {&flag_ptr, &arrived_ptr, &epoch_ptr, &release_ptr, &result.domain_blocks};
    HIP_CHECK(hipLaunchCooperativeKernel(reinterpret_cast<void*>(dpx_partition_sync_kernel),
                                         dim3(result.domain_blocks), dim3(kDomainThreads), domain_args, 0,
                                         streams[0]->stream));
    HIP_CHECK(hipGetLastError());
    if (!ready_path.empty()) {
      std::ofstream ready(ready_path);
      if (!ready) {
        throw std::runtime_error("cannot write ready file " + ready_path);
      }
      ready << "cooperative-hold\n";
    }
    if (hold_sec > 0) {
      std::this_thread::sleep_for(std::chrono::seconds(hold_sec));
    }
    const int release_value = 1;
    HIP_CHECK(hipMemcpyAsync(release_ptr, &release_value, sizeof(release_value), hipMemcpyHostToDevice,
                             streams[1]->stream));
    HIP_CHECK(hipStreamSynchronize(streams[1]->stream));
    std::vector<int> domain_host(static_cast<std::size_t>(result.domain_blocks) * 2);
    HIP_CHECK(hipMemcpyAsync(domain_host.data(), flag_ptr, domain_host.size() * sizeof(int),
                             hipMemcpyDeviceToHost, streams[0]->stream));
    HIP_CHECK(hipStreamSynchronize(streams[0]->stream));
    int domain_errors = 0;
    for (int block = 0; block < result.domain_blocks; ++block) {
      if (domain_host[static_cast<std::size_t>(result.domain_blocks + block)] != result.domain_blocks) {
        domain_errors += 1;
      }
    }
    if (domain_errors != 0) {
      throw std::runtime_error("DPX partition grid sync failed on " + std::to_string(domain_errors) +
                               " blocks");
    }
    result.domain_sync = 1;
    std::cout << "dpx domain sync blocks " << result.domain_blocks << std::endl;

    const dim3 init_block(kTile, kTile);
    const dim3 init_grid(kGemmN / kTile, kGemmN / kTile);
    init_matrix_kernel<<<init_grid, init_block, 0, streams[0]->stream>>>(matrix_a->as<float>(), kGemmN, 0);
    HIP_CHECK(hipGetLastError());
    init_matrix_kernel<<<init_grid, init_block, 0, streams[0]->stream>>>(matrix_b->as<float>(), kGemmN, 1);
    HIP_CHECK(hipGetLastError());
    constexpr int kBandwidthBlock = 256;
    const int bandwidth_grid =
        static_cast<int>((kBandwidthCount + kBandwidthBlock - 1) / kBandwidthBlock);
    init_bandwidth_kernel<<<bandwidth_grid, kBandwidthBlock, 0, streams[0]->stream>>>(
        bandwidth_a->as<float>(), bandwidth_b->as<float>(), kBandwidthCount);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipStreamSynchronize(streams[0]->stream));

    for (int warmup = 0; warmup < 2; ++warmup) {
      launch_gemm(matrix_a->as<float>(), matrix_b->as<float>(), gemm_out[0], streams[0]->stream);
      launch_triad(bandwidth_a->as<float>(), bandwidth_b->as<float>(), bandwidth_out[0],
                   streams[0]->stream);
    }
    HIP_CHECK(hipStreamSynchronize(streams[0]->stream));
    result.verification_errors +=
        verify_outputs({gemm_out[0]}, {bandwidth_out[0]}, streams[0]->stream, &result.max_abs_error);
    if (result.verification_errors != 0) {
      throw std::runtime_error("warmup verification failed");
    }

    if (!ready_path.empty()) {
      std::ofstream ready(ready_path);
      if (!ready) {
        throw std::runtime_error("cannot write ready file " + ready_path);
      }
      ready << "ready\n";
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(duration_sec);
    while (std::chrono::steady_clock::now() < deadline) {
      for (int stream = 0; stream < kStreams; ++stream) {
        launch_gemm(matrix_a->as<float>(), matrix_b->as<float>(), gemm_out[stream], streams[stream]->stream);
        launch_triad(bandwidth_a->as<float>(), bandwidth_b->as<float>(), bandwidth_out[stream],
                     streams[stream]->stream);
        result.iterations += 1;
      }
      for (const std::unique_ptr<StreamHandle>& stream : streams) {
        HIP_CHECK(hipStreamSynchronize(stream->stream));
      }
      result.verification_errors +=
          verify_outputs(gemm_out, bandwidth_out, streams[0]->stream, &result.max_abs_error);
      if (result.verification_errors != 0) {
        throw std::runtime_error("dispatch verification failed");
      }
    }

    EventHandle start;
    EventHandle stop;
    HIP_CHECK(hipEventRecord(start.event, streams[0]->stream));
    for (int sample = 0; sample < kGemmSamples; ++sample) {
      launch_gemm(matrix_a->as<float>(), matrix_b->as<float>(), gemm_out[0], streams[0]->stream);
    }
    HIP_CHECK(hipEventRecord(stop.event, streams[0]->stream));
    HIP_CHECK(hipEventSynchronize(stop.event));
    float gemm_ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&gemm_ms, start.event, stop.event));
    const double gemm_flops = static_cast<double>(kGemmSamples) * 2.0 * kGemmN * kGemmN * kGemmN;
    result.gemm_gflops = gemm_ms > 0.0f ? gemm_flops / (static_cast<double>(gemm_ms) * 1.0e6) : 0.0;

    HIP_CHECK(hipEventRecord(start.event, streams[0]->stream));
    for (int sample = 0; sample < kBandwidthSamples; ++sample) {
      launch_triad(bandwidth_a->as<float>(), bandwidth_b->as<float>(), bandwidth_out[0], streams[0]->stream);
    }
    HIP_CHECK(hipEventRecord(stop.event, streams[0]->stream));
    HIP_CHECK(hipEventSynchronize(stop.event));
    float bandwidth_ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&bandwidth_ms, start.event, stop.event));
    const double bytes = static_cast<double>(kBandwidthSamples) * static_cast<double>(kBandwidthCount) *
                         sizeof(float) * 3.0;
    result.bandwidth_gbs =
        bandwidth_ms > 0.0f ? bytes / (static_cast<double>(bandwidth_ms) * 1.0e6) : 0.0;

    for (const std::unique_ptr<StreamHandle>& stream : streams) {
      HIP_CHECK(hipStreamSynchronize(stream->stream));
    }
    result.verification_errors +=
        verify_outputs(gemm_out, bandwidth_out, streams[0]->stream, &result.max_abs_error);

    std::cout << std::fixed << std::setprecision(3) << "iterations " << result.iterations << " gemm_gflops "
              << result.gemm_gflops << " bandwidth_gbs " << result.bandwidth_gbs
              << " verification_errors " << result.verification_errors << " max_abs_error "
              << std::setprecision(8) << result.max_abs_error << std::endl;

    if (result.multiprocessor_count != expected_cus) {
      throw std::runtime_error("HIP multiprocessor count " +
                               std::to_string(result.multiprocessor_count) + " != expected " +
                               std::to_string(expected_cus));
    }
    if (result.iterations <= 0 || result.verification_errors != 0 || result.gemm_gflops < 1.0 ||
        result.bandwidth_gbs < 10.0) {
      throw std::runtime_error("dispatch metrics or verification did not meet the pass floor");
    }
    result.ok = true;
  } catch (const std::exception& ex) {
    result.ok = false;
    result.error = ex.what();
    std::fprintf(stderr, "worker gpu %d failed: %s\n", gpu_index, ex.what());
  }
  write_result(result_path, result);
  return result.ok ? 0 : 1;
}

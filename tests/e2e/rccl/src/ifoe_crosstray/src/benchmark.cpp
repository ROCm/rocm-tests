// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "benchmark.hpp"

#include "checks.hpp"
#include "kernels.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ifoe {
namespace {

/** Report a cleanup failure without throwing from a destructor. */
void reportHipCleanup(hipError_t status, const char* operation) noexcept {
  if (status != hipSuccess) {
    std::cerr << operation << " cleanup failed: " << hipGetErrorString(status)
              << '\n';
  }
}

/** Report an RCCL cleanup failure without throwing from a destructor. */
void reportRcclCleanup(ncclResult_t status, const char* operation) noexcept {
  if (status != ncclSuccess) {
    std::cerr << operation << " cleanup failed: " << ncclGetErrorString(status)
              << '\n';
  }
}

/** Report an MPI cleanup failure without throwing from a destructor. */
void reportMpiCleanup(int status, const char* operation) noexcept {
  if (status != MPI_SUCCESS) {
    std::cerr << operation << " cleanup failed with status " << status << '\n';
  }
}

/** Own one HIP allocation and free it on every exit path. */
template <typename T>
class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t count) : count_(count) {
    HIP_CHECK(
        hipMalloc(reinterpret_cast<void**>(&pointer_), count_ * sizeof(T)));
  }

  ~DeviceBuffer() {
    if (pointer_ != nullptr) {
      reportHipCleanup(hipFree(pointer_), "hipFree");
    }
  }

  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  /** Return the typed device pointer. */
  T* get() const noexcept { return pointer_; }

 private:
  T* pointer_{nullptr};
  std::size_t count_{0};
};

/** Own a pair of HIP events used for one-rank stream timing. */
class EventPair {
 public:
  EventPair() {
    HIP_CHECK(hipEventCreate(&start_));
    try {
      HIP_CHECK(hipEventCreate(&stop_));
    } catch (...) {
      reportHipCleanup(hipEventDestroy(start_), "hipEventDestroy");
      throw;
    }
  }

  ~EventPair() {
    reportHipCleanup(hipEventDestroy(stop_), "hipEventDestroy");
    reportHipCleanup(hipEventDestroy(start_), "hipEventDestroy");
  }

  /** Return the start event. */
  hipEvent_t start() const noexcept { return start_; }

  /** Return the stop event. */
  hipEvent_t stop() const noexcept { return stop_; }

 private:
  hipEvent_t start_{nullptr};
  hipEvent_t stop_{nullptr};
};

/** Return the host portion before the first DNS suffix. */
std::string shortHostname(std::string host) {
  const auto dot = host.find('.');
  if (dot != std::string::npos) {
    host.resize(dot);
  }
  return host;
}

/** Return true when two host spellings identify the same short host. */
bool sameHost(const std::string& left, const std::string& right) {
  return left == right || shortHostname(left) == shortHostname(right);
}

/** Convert a finite double into a JSON-safe value. */
double finiteOrZero(double value) {
  return std::isfinite(value) ? value : 0.0;
}

}  // namespace

RcclBenchmark::RcclBenchmark(const BenchmarkConfig& config,
                             const TopologyConfig& topology, MPI_Comm world)
    : config_(config), topology_(topology), world_(world) {
  MPI_CHECK(MPI_Comm_rank(world_, &rank_));
  MPI_CHECK(MPI_Comm_size(world_, &world_size_));
  if (world_size_ != topology_.selected_rank_count) {
    throw std::runtime_error("MPI world size does not match topology group");
  }

  try {
    // Step 1: derive the node-local rank without relying on launcher variables.
    MPI_CHECK(MPI_Comm_split_type(world_, MPI_COMM_TYPE_SHARED, rank_,
                                  MPI_INFO_NULL, &local_));
    MPI_CHECK(MPI_Comm_rank(local_, &local_rank_));

    // Step 2: map the local rank to the explicit GPU list for this host.
    char processor[MPI_MAX_PROCESSOR_NAME] = {};
    int processor_length = 0;
    MPI_CHECK(MPI_Get_processor_name(processor, &processor_length));
    std::vector<int> local_gpu_ids;
    for (const auto& placement : topology_.placements) {
      if (sameHost(placement.host,
                   std::string(processor, processor_length))) {
        local_gpu_ids.push_back(placement.gpu_id);
      }
    }
    if (local_gpu_ids.empty() && topology_.placements.size() ==
                                     static_cast<std::size_t>(world_size_)) {
      // A launcher may report a canonical host name while the manifest uses an
      // alias. Rank order remains deterministic under the runner host spec.
      device_id_ =
          topology_.placements.at(static_cast<std::size_t>(rank_)).gpu_id;
    } else {
      if (local_rank_ < 0 ||
          local_rank_ >= static_cast<int>(local_gpu_ids.size())) {
        throw std::runtime_error("local MPI rank has no topology GPU mapping");
      }
      device_id_ = local_gpu_ids.at(static_cast<std::size_t>(local_rank_));
    }
    HIP_CHECK(hipSetDevice(device_id_));
    HIP_CHECK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));

    // Step 3: bootstrap one RCCL communicator through MPI.
    ncclUniqueId unique_id{};
    if (rank_ == 0) {
      RCCL_CHECK(ncclGetUniqueId(&unique_id));
    }
    MPI_CHECK(MPI_Bcast(&unique_id, static_cast<int>(sizeof(unique_id)),
                        MPI_BYTE, 0, world_));
    RCCL_CHECK(ncclCommInitRank(&communicator_, world_size_, unique_id, rank_));
  } catch (...) {
    if (communicator_ != nullptr) {
      reportRcclCleanup(ncclCommDestroy(communicator_), "ncclCommDestroy");
      communicator_ = nullptr;
    }
    if (stream_ != nullptr) {
      reportHipCleanup(hipStreamDestroy(stream_), "hipStreamDestroy");
      stream_ = nullptr;
    }
    if (local_ != MPI_COMM_NULL) {
      reportMpiCleanup(MPI_Comm_free(&local_), "MPI_Comm_free");
    }
    throw;
  }
}

RcclBenchmark::~RcclBenchmark() {
  if (communicator_ != nullptr) {
    reportRcclCleanup(ncclCommDestroy(communicator_), "ncclCommDestroy");
  }
  if (stream_ != nullptr) {
    reportHipCleanup(hipSetDevice(device_id_), "hipSetDevice");
    reportHipCleanup(hipStreamDestroy(stream_), "hipStreamDestroy");
  }
  if (local_ != MPI_COMM_NULL) {
    reportMpiCleanup(MPI_Comm_free(&local_), "MPI_Comm_free");
  }
}

std::vector<Measurement> RcclBenchmark::run() {
  std::vector<Measurement> measurements;
  for (std::size_t bytes = config_.min_bytes;;) {
    measurements.push_back(runSize(bytes));
    if (bytes >= config_.max_bytes) {
      break;
    }
    if (bytes > config_.max_bytes / config_.factor) {
      bytes = config_.max_bytes;
    } else {
      bytes *= config_.factor;
    }
  }
  return measurements;
}

Measurement RcclBenchmark::runSize(std::size_t bytes) {
  if (bytes % sizeof(float) != 0) {
    throw std::runtime_error("message size must be divisible by sizeof(float)");
  }
  const std::size_t total_elements = bytes / sizeof(float);
  const bool all_reduce = config_.collective == Collective::kAllReduce;
  if (!all_reduce &&
      total_elements % static_cast<std::size_t>(world_size_) != 0) {
    throw std::runtime_error(
        "AllGather message elements must divide evenly across ranks");
  }
  const std::size_t send_elements =
      all_reduce ? total_elements
                 : total_elements / static_cast<std::size_t>(world_size_);
  const std::size_t receive_elements = total_elements;

  DeviceBuffer<float> send(send_elements);
  DeviceBuffer<float> receive(receive_elements);
  DeviceBuffer<unsigned long long> mismatch(1);
  launchFill(send.get(), send_elements, static_cast<float>(rank_ + 1), stream_);
  HIP_CHECK(hipMemsetAsync(receive.get(), 0,
                           receive_elements * sizeof(float), stream_));
  HIP_CHECK(hipStreamSynchronize(stream_));

  /** Submit the configured collective once on this rank's stream. */
  const auto submit_collective = [&]() {
    if (all_reduce) {
      RCCL_CHECK(ncclAllReduce(send.get(), receive.get(), total_elements,
                               ncclFloat, ncclSum, communicator_, stream_));
    } else {
      RCCL_CHECK(ncclAllGather(send.get(), receive.get(), send_elements,
                               ncclFloat, communicator_, stream_));
    }
  };

  // Step 1: warm the RCCL transport before collecting performance samples.
  for (int iteration = 0; iteration < config_.warmup_iterations; ++iteration) {
    submit_collective();
  }
  HIP_CHECK(hipStreamSynchronize(stream_));
  MPI_CHECK(MPI_Barrier(world_));

  // Step 2: time each operation on the HIP stream and retain the slowest rank.
  EventPair events;
  double local_seconds = 0.0;
  for (int iteration = 0; iteration < config_.measured_iterations; ++iteration) {
    HIP_CHECK(hipEventRecord(events.start(), stream_));
    submit_collective();
    HIP_CHECK(hipEventRecord(events.stop(), stream_));
    HIP_CHECK(hipEventSynchronize(events.stop()));
    float milliseconds = 0.0F;
    HIP_CHECK(
        hipEventElapsedTime(&milliseconds, events.start(), events.stop()));
    local_seconds += static_cast<double>(milliseconds) / 1000.0;
  }
  double maximum_seconds = 0.0;
  MPI_CHECK(MPI_Allreduce(&local_seconds, &maximum_seconds, 1, MPI_DOUBLE,
                          MPI_MAX, world_));

  // Step 3: validate the final device result without copying the large buffer.
  HIP_CHECK(hipMemsetAsync(mismatch.get(), 0, sizeof(unsigned long long),
                           stream_));
  if (all_reduce) {
    const float expected =
        static_cast<float>(world_size_ * (world_size_ + 1) / 2);
    launchValidateAllReduce(receive.get(), receive_elements, expected,
                            mismatch.get(), stream_);
  } else {
    launchValidateAllGather(receive.get(), send_elements, world_size_,
                            mismatch.get(), stream_);
  }
  unsigned long long local_mismatches = 0;
  HIP_CHECK(hipMemcpyAsync(&local_mismatches, mismatch.get(),
                           sizeof(local_mismatches), hipMemcpyDeviceToHost,
                           stream_));
  HIP_CHECK(hipStreamSynchronize(stream_));
  unsigned long long global_mismatches = 0;
  MPI_CHECK(MPI_Allreduce(&local_mismatches, &global_mismatches, 1,
                          MPI_UNSIGNED_LONG_LONG, MPI_SUM, world_));

  Measurement measurement;
  measurement.bytes = bytes;
  measurement.average_seconds =
      maximum_seconds / static_cast<double>(config_.measured_iterations);
  if (measurement.average_seconds > 0.0) {
    measurement.algorithm_bandwidth_gbps =
        static_cast<double>(bytes) / measurement.average_seconds / 1.0e9;
  }
  const double rank_factor =
      world_size_ > 0
          ? static_cast<double>(world_size_ - 1) / world_size_
          : 0.0;
  measurement.bus_bandwidth_gbps =
      measurement.algorithm_bandwidth_gbps *
      (all_reduce ? 2.0 * rank_factor : rank_factor);
  if (config_.theoretical_bandwidth_gbps > 0.0) {
    measurement.efficiency_percent =
        100.0 * measurement.bus_bandwidth_gbps /
        config_.theoretical_bandwidth_gbps;
  }
  measurement.mismatches = global_mismatches;

  const bool finite = std::isfinite(measurement.average_seconds) &&
                      measurement.average_seconds > 0.0 &&
                      std::isfinite(measurement.bus_bandwidth_gbps);
  const bool smoke = topology_.name == "1P1G";
  const bool bandwidth_pass =
      smoke ||
      measurement.bus_bandwidth_gbps >= config_.min_bus_bandwidth_gbps;
  const bool efficiency_pass =
      smoke || measurement.efficiency_percent >= config_.min_efficiency_percent;
  measurement.passed = finite && global_mismatches == 0 && bandwidth_pass &&
                       efficiency_pass;
  return measurement;
}

nlohmann::json makeResultJson(
    const BenchmarkConfig& config, const TopologyConfig& topology,
    const std::vector<Measurement>& measurements, int world_size) {
  nlohmann::json result{
      {"test_name",
       "ifoe_crosstray_rccl_allgather_ifoe_subsystem"},
      {"topology", topology.name},
      {"group", config.group},
      {"collective", collectiveName(config.collective)},
      {"xrsec", topology.xrsec},
      {"world_size", world_size},
      {"fabric_switch", topology.fabric_switch},
      {"port_mode", topology.port_mode},
      {"passed", !measurements.empty()},
      {"measurements", nlohmann::json::array()},
  };
  for (const auto& measurement : measurements) {
    result["measurements"].push_back(
        {{"bytes", measurement.bytes},
         {"average_seconds", finiteOrZero(measurement.average_seconds)},
         {"algorithm_bandwidth_GBs",
          finiteOrZero(measurement.algorithm_bandwidth_gbps)},
         {"bus_bandwidth_GBs",
          finiteOrZero(measurement.bus_bandwidth_gbps)},
         {"efficiency_percent",
          finiteOrZero(measurement.efficiency_percent)},
         {"mismatches", measurement.mismatches},
         {"passed", measurement.passed}});
    result["passed"] = result["passed"].get<bool>() && measurement.passed;
  }
  return result;
}

}  // namespace ifoe

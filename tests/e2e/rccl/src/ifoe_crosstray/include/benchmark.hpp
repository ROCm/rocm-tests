// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#pragma once

#include "config.hpp"

#include <hip/hip_runtime.h>
#include <mpi.h>
#include <nlohmann/json_fwd.hpp>
#include <rccl/rccl.h>

#include <cstddef>
#include <vector>

namespace ifoe {

/** Metrics and validation state for one collective message size. */
struct Measurement {
  std::size_t bytes{0};
  double average_seconds{0.0};
  double algorithm_bandwidth_gbps{0.0};
  double bus_bandwidth_gbps{0.0};
  double efficiency_percent{0.0};
  unsigned long long mismatches{0};
  bool passed{false};
};

/** Own the RCCL/HIP resources and execute the configured size sweep. */
class RcclBenchmark {
 public:
  RcclBenchmark(const BenchmarkConfig& config, const TopologyConfig& topology,
                MPI_Comm world);
  ~RcclBenchmark();

  RcclBenchmark(const RcclBenchmark&) = delete;
  RcclBenchmark& operator=(const RcclBenchmark&) = delete;

  /** Execute warmup, timed, and validation phases for every message size. */
  std::vector<Measurement> run();

  /** Return the GPU ordinal selected for this process. */
  int deviceId() const noexcept { return device_id_; }

 private:
  /** Execute and validate one message size. */
  Measurement runSize(std::size_t bytes);

  const BenchmarkConfig& config_;
  const TopologyConfig& topology_;
  MPI_Comm world_;
  MPI_Comm local_{MPI_COMM_NULL};
  int rank_{0};
  int world_size_{0};
  int local_rank_{0};
  int device_id_{-1};
  hipStream_t stream_{nullptr};
  ncclComm_t communicator_{nullptr};
};

/** Convert rank-zero measurements and test metadata to output JSON. */
nlohmann::json makeResultJson(const BenchmarkConfig& config,
                              const TopologyConfig& topology,
                              const std::vector<Measurement>& measurements,
                              int world_size);

}  // namespace ifoe

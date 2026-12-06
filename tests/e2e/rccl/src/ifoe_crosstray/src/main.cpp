// Copyright Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT

#include "benchmark.hpp"
#include "checks.hpp"
#include "config.hpp"

#include <mpi.h>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {

/** Write JSON through a temporary file so readers never observe partial data. */
void writeResult(const std::filesystem::path& path,
                 const nlohmann::json& result) {
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }
  const auto temporary = path.string() + ".tmp";
  {
    std::ofstream stream(temporary);
    if (!stream) {
      throw std::runtime_error("cannot create result file: " + temporary);
    }
    stream << result.dump(2) << '\n';
  }
  std::filesystem::rename(temporary, path);
}

}  // namespace

/** Initialize MPI, run one topology group, and return a stable process status. */
int main(int argc, char** argv) {
  int initialized = 0;
  int rank = 0;
  try {
    int provided = 0;
    MPI_CHECK(MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided));
    initialized = 1;
    MPI_CHECK(MPI_Comm_rank(MPI_COMM_WORLD, &rank));
    if (provided < MPI_THREAD_FUNNELED) {
      throw std::runtime_error("MPI does not provide MPI_THREAD_FUNNELED");
    }

    // Step 1: every rank parses the same immutable topology and options.
    const auto config = ifoe::parseArguments(argc, argv);
    const auto topology = ifoe::loadTopology(config);

    // Step 2: execute the configured collective sweep and validate each size.
    std::vector<ifoe::Measurement> measurements;
    {
      ifoe::RcclBenchmark benchmark(config, topology, MPI_COMM_WORLD);
      measurements = benchmark.run();
    }
    int world_size = 0;
    MPI_CHECK(MPI_Comm_size(MPI_COMM_WORLD, &world_size));
    const auto result =
        ifoe::makeResultJson(config, topology, measurements, world_size);

    // Step 3: rank zero publishes one deterministic machine-readable result.
    int passed = result.value("passed", false) ? 1 : 0;
    if (rank == 0) {
      writeResult(config.output_file, result);
      std::cout << result.dump(2) << '\n';
    }
    MPI_CHECK(MPI_Bcast(&passed, 1, MPI_INT, 0, MPI_COMM_WORLD));
    MPI_CHECK(MPI_Finalize());
    initialized = 0;
    return passed == 1 ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "rank " << rank << ": " << error.what() << '\n';
    if (initialized != 0) {
      MPI_Abort(MPI_COMM_WORLD, 2);
    }
    return 2;
  }
}

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.21)

# Shared ROCm path resolution and CMAKE_PREFIX_PATH setup.
if(NOT ROCM_TEST_CMAKE_MODULE_DIR)
  message(FATAL_ERROR "ROCM_TEST_CMAKE_MODULE_DIR is not set; build through the pytest builder fixture.")
endif()
list(APPEND CMAKE_MODULE_PATH "${ROCM_TEST_CMAKE_MODULE_DIR}")
include(rocm_setup)

if(NOT GPU_ARCH)
  message(FATAL_ERROR "GPU_ARCH is not set. Pass -DGPU_ARCH=<arch> (e.g. gfx942) to cmake.")
endif()

project(hip_graph_low_roi_collapse LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Compiler detection: prefer what the conftest passes via -DCMAKE_CXX_COMPILER /
# -DCMAKE_HIP_COMPILER; fall back to hipcc when clang++ is not available.
if(NOT CMAKE_CXX_COMPILER MATCHES "hipcc")
  set(_HIPCC "${ROCM_PATH}/bin/hipcc")
  if(EXISTS "${_HIPCC}")
    set(CMAKE_CXX_COMPILER "${_HIPCC}" CACHE FILEPATH "HIP compiler" FORCE)
  endif()
endif()

find_package(hip CONFIG REQUIRED)
find_package(Threads REQUIRED)

# One executable per workload. The workloads only print numbers; every pass/fail
# decision is made by the Python driver, so thresholds change without a rebuild.
function(add_workload name)
  set_source_files_properties(${name}.cpp PROPERTIES LANGUAGE HIP)
  add_executable(${name} ${name}.cpp)
  target_compile_options(${name} PRIVATE
      -O2
      -Wall
      -Wextra
      -Wno-unused-parameter
      "--offload-arch=${GPU_ARCH}"
  )
  target_link_libraries(${name} PRIVATE hip::host Threads::Threads)
endfunction()

add_workload(collapse_correctness)
add_workload(tiny_graph_deps)
add_workload(barrier_cost_sweep)
add_workload(launch_latency)
add_workload(topology_collapse)
add_workload(aql_gap_stress)

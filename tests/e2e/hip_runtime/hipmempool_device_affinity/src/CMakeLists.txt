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

project(hipmempool_device_affinity LANGUAGES CXX HIP)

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

# ---------------------------------------------------------------------------
# Helper: define a HIP executable linked against the shared test_utils.h.
# ---------------------------------------------------------------------------
function(add_hip_binary target_name source_file)
    set_source_files_properties(${source_file} PROPERTIES LANGUAGE HIP)
    add_executable(${target_name} ${source_file})
    target_include_directories(${target_name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_options(${target_name} PRIVATE
        -O2 -g
        -Wall
        -Wextra
        "--offload-arch=${GPU_ARCH}"
    )
    target_link_libraries(${target_name} PRIVATE hip::host pthread)
endfunction()

# ---------------------------------------------------------------------------
# mempool_import_residency -- single-process device sweep / single-device check.
# ---------------------------------------------------------------------------
add_hip_binary(mempool_import_residency mempool_import_residency.cpp)

# ---------------------------------------------------------------------------
# mempool_ipc_producer_consumer -- cross-process IPC export/import.
# ---------------------------------------------------------------------------
add_hip_binary(mempool_ipc_producer_consumer mempool_ipc_producer_consumer.cpp)

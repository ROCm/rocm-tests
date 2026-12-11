# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.21)

# ROCM_PATH must be passed explicitly; the pytest builder fixture and run.sh both do.
if(NOT ROCM_PATH)
  message(FATAL_ERROR "ROCM_PATH is not set. Pass -DROCM_PATH=<ROCm install root> to cmake.")
endif()

# Pytest builds pass ROCM_TEST_CMAKE_MODULE_DIR; standalone builds (run.sh) pass ROCM_PATH and GPU_TARGETS.
if(ROCM_TEST_CMAKE_MODULE_DIR)
  list(APPEND CMAKE_MODULE_PATH "${ROCM_TEST_CMAKE_MODULE_DIR}")
  include(rocm_setup)
else()
  list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")
  list(APPEND CMAKE_MODULE_PATH "${ROCM_PATH}/lib/cmake/hip")
  set(HIP_PLATFORM "amd")
endif()

if(NOT GPU_ARCH AND GPU_TARGETS)
  set(GPU_ARCH "${GPU_TARGETS}")
endif()
if(NOT GPU_ARCH)
  message(FATAL_ERROR "GPU_ARCH is not set. Pass -DGPU_ARCH=<arch> (e.g. gfx942) to cmake.")
endif()

project(cgroup_memory_exhaustion LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)

find_package(hip CONFIG REQUIRED)
find_package(Threads REQUIRED)

set(_SOURCES
  src/main.cpp
  src/cgroup_limit.cpp
  src/inference_session.cpp
)
set_source_files_properties(${_SOURCES} PROPERTIES LANGUAGE HIP)

add_executable(cgroup_memory_exhaustion_workload ${_SOURCES})
target_include_directories(cgroup_memory_exhaustion_workload PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(cgroup_memory_exhaustion_workload PRIVATE -O2 -Wall -Wextra "--offload-arch=${GPU_ARCH}")
target_link_libraries(cgroup_memory_exhaustion_workload PRIVATE hip::host Threads::Threads)

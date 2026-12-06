# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.21)

# Locate ROCm. Honor ROCM_PATH env var, fall back to /opt/rocm.
if(NOT DEFINED ROCM_PATH)
    if(DEFINED ENV{ROCM_PATH})
        set(ROCM_PATH $ENV{ROCM_PATH})
    else()
        set(ROCM_PATH "/opt/rocm")
    endif()
endif()

list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}" "${ROCM_PATH}/lib/cmake")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# HIP language via amdclang++ (CMake's HIP language support rejects the
# hipcc wrapper). Compiler must be set before project(). The rocm-tests
# builder_plugin passes -DCMAKE_HIP_COMPILER explicitly, so this fallback
# only applies to standalone/manual builds.
if(NOT DEFINED CMAKE_HIP_COMPILER)
    set(CMAKE_HIP_COMPILER "${ROCM_PATH}/llvm/bin/amdclang++")
endif()

project(ifoe_crosstray_rccl_allgather_ifoe_subsystem VERSION 1.0.0 LANGUAGES CXX HIP)

set(IFOE_GPU_ARCHITECTURES "gfx1250" CACHE STRING
    "Semicolon-separated AMD GPU architectures for HIP kernels")
set(CMAKE_HIP_ARCHITECTURES "${IFOE_GPU_ARCHITECTURES}")

if(NOT MPI_CXX_COMPILER AND EXISTS "/usr/lib64/openmpi/bin/mpicxx")
  set(MPI_CXX_COMPILER "/usr/lib64/openmpi/bin/mpicxx")
endif()
find_package(MPI REQUIRED COMPONENTS CXX)
find_package(hip CONFIG REQUIRED)
find_package(rccl CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)

add_executable(ifoe_crosstray_rccl_allgather_ifoe_subsystem
  src/main.cpp
  src/config.cpp
  src/benchmark.cpp
  src/kernels.hip.cpp
)
set_target_properties(ifoe_crosstray_rccl_allgather_ifoe_subsystem PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)

set_source_files_properties(src/kernels.hip.cpp PROPERTIES LANGUAGE HIP)

target_include_directories(ifoe_crosstray_rccl_allgather_ifoe_subsystem PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(ifoe_crosstray_rccl_allgather_ifoe_subsystem PRIVATE
  hip::host
  MPI::MPI_CXX
  nlohmann_json::nlohmann_json
  roc::rccl
)

target_compile_options(ifoe_crosstray_rccl_allgather_ifoe_subsystem PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>
  $<$<COMPILE_LANGUAGE:HIP>:-Wall;-Wextra>
)

install(TARGETS ifoe_crosstray_rccl_allgather_ifoe_subsystem RUNTIME DESTINATION bin)

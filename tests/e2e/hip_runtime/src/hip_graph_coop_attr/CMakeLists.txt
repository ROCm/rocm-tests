# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.21)

if(NOT ROCM_TEST_CMAKE_MODULE_DIR)
  message(FATAL_ERROR "ROCM_TEST_CMAKE_MODULE_DIR is not set; build through the pytest builder fixture.")
endif()
list(APPEND CMAKE_MODULE_PATH "${ROCM_TEST_CMAKE_MODULE_DIR}")
include(rocm_setup)

if(NOT GPU_ARCH)
  message(FATAL_ERROR "GPU_ARCH is not set. Pass -DGPU_ARCH=<arch> (e.g. gfx942) to cmake.")
endif()

project(hip_graph_coop_attr_test LANGUAGES CXX HIP)

set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)

find_package(hip CONFIG REQUIRED)

set(TARGET_NAME graph_coop_attr_test)
set(HIP_SOURCES src/graph_coop_attr_test.hip)
set_source_files_properties(${HIP_SOURCES} PROPERTIES LANGUAGE HIP)

add_executable(${TARGET_NAME} ${HIP_SOURCES})
target_compile_options(${TARGET_NAME} PRIVATE
  -O3
  "--offload-arch=${GPU_ARCH}"
)
target_link_libraries(${TARGET_NAME} PRIVATE hip::host ${CMAKE_DL_LIBS})

message(STATUS "Building ${TARGET_NAME} for GPU architecture: ${GPU_ARCH}")
message(STATUS "ROCm path: ${ROCM_PATH}")

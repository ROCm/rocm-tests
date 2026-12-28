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

# Windows: the HIP SDK has no CMake HIP language support, so hipcc builds the worker.
if(CMAKE_HOST_WIN32)
  project(large_vram_buffer LANGUAGES NONE)
  include(hipcc_windows)
  rocm_win_hipcc_exe(large_vram_worker worker.cpp)
  return()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

project(large_vram_buffer LANGUAGES CXX HIP)

find_package(hip CONFIG REQUIRED)

add_executable(large_vram_worker worker.cpp)
set_source_files_properties(worker.cpp PROPERTIES LANGUAGE HIP)
target_compile_options(large_vram_worker PRIVATE -O2)
target_link_libraries(large_vram_worker PRIVATE hip::device)
set_target_properties(large_vram_worker PROPERTIES HIP_ARCHITECTURES "${GPU_ARCH}")

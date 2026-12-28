# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
#
# HMM unified-memory oversubscription suite: the hmm_um_oversub binary and the
# libhmm_um_managed_alloc.so PyTorch allocator used by framework_smoke.py.
#
# The binary is built for both <gfx>:xnack+ and <gfx>:xnack-. The XNACK-on
# subtests need the xnack+ image for recoverable page faults; xnack0 runs with
# HSA_XNACK=0, where an xnack+-only binary is rejected with "device kernel
# image is invalid" before any kernel can launch.

cmake_minimum_required(VERSION 3.21)

if(NOT ROCM_TEST_CMAKE_MODULE_DIR)
  message(FATAL_ERROR "ROCM_TEST_CMAKE_MODULE_DIR is not set; build through the pytest builder fixture.")
endif()
list(APPEND CMAKE_MODULE_PATH "${ROCM_TEST_CMAKE_MODULE_DIR}")
include(rocm_setup)

if(NOT GPU_ARCH)
  message(FATAL_ERROR "GPU_ARCH is not set. Pass -DGPU_ARCH=<arch> (e.g. gfx942) to cmake.")
endif()

project(hmm_um_oversub LANGUAGES CXX HIP)

set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(hip CONFIG REQUIRED)
find_package(Threads REQUIRED)

# GPU_ARCH may carry target-id features (gfx942:sramecc+); the xnack variants
# are appended here, so keep only the bare gfx id.
string(REGEX REPLACE ":.*$" "" _HMM_GFX "${GPU_ARCH}")
set(_HMM_ARCHS "${_HMM_GFX}:xnack+;${_HMM_GFX}:xnack-")
message(STATUS "hmm_um_oversub HIP architectures: ${_HMM_ARCHS}")

add_executable(hmm_um_oversub hmm_um_oversub.cpp)
set_source_files_properties(hmm_um_oversub.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(hmm_um_oversub PRIVATE hip::device Threads::Threads)
set_target_properties(hmm_um_oversub PROPERTIES
  HIP_ARCHITECTURES "${_HMM_ARCHS}"
  BUILD_RPATH "${ROCM_PATH}/lib;${ROCM_PATH}/lib64"
)

# framework_smoke.py installs this as PyTorch's allocator. It resolves HIP from
# the runtime PyTorch already loaded, so it does not link against HIP.
add_library(hmm_um_managed_alloc SHARED hmm_um_managed_alloc.cpp)
set_source_files_properties(hmm_um_managed_alloc.cpp PROPERTIES LANGUAGE CXX)
target_link_libraries(hmm_um_managed_alloc PRIVATE ${CMAKE_DL_LIBS})

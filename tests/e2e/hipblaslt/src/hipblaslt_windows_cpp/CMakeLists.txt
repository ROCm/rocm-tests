# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Windows-only build of the hipBLASLt C++ tests that Linux compiles directly with
# hipcc (mini_residual_app, gemm_heuristic_workspace_budget). The Windows HIP SDK
# has no CMake HIP language support, so these are built with hipcc through the
# shared hipcc_windows helper.

cmake_minimum_required(VERSION 3.21)

if(NOT CMAKE_HOST_WIN32)
  message(FATAL_ERROR "This project is for Windows only. Linux builds these sources through compile_binary.")
endif()

if(NOT ROCM_TEST_CMAKE_MODULE_DIR)
  message(FATAL_ERROR "ROCM_TEST_CMAKE_MODULE_DIR is not set; build through the pytest builder fixture.")
endif()
list(APPEND CMAKE_MODULE_PATH "${ROCM_TEST_CMAKE_MODULE_DIR}")
include(rocm_setup)

project(hipblaslt_windows_cpp LANGUAGES NONE)

if(NOT EXISTS "${ROCM_PATH}/include/hipblaslt/hipblaslt.h")
  message(FATAL_ERROR "hipBLASLt headers not found under ${ROCM_PATH}/include.")
endif()

include(hipcc_windows)
rocm_win_hipcc_exe(mini_residual_app "${CMAKE_CURRENT_SOURCE_DIR}/../mini_residual_app.cpp"
                   LIBS hipblaslt)
rocm_win_hipcc_exe(gemm_heuristic_workspace_budget
                   "${CMAKE_CURRENT_SOURCE_DIR}/../gemm_heuristic_workspace_budget.cpp"
                   LIBS hipblaslt hipblas)
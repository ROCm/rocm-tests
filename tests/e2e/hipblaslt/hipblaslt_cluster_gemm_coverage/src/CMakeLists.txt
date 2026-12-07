# Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

cmake_minimum_required(VERSION 3.21)

if(NOT DEFINED ROCM_PATH)
  if(DEFINED ENV{ROCM_PATH})
    set(ROCM_PATH "$ENV{ROCM_PATH}")
  else()
    set(ROCM_PATH "/opt/rocm")
  endif()
endif()

if(NOT DEFINED CMAKE_HIP_COMPILER AND EXISTS "${ROCM_PATH}/lib/llvm/bin/clang++")
  set(CMAKE_HIP_COMPILER "${ROCM_PATH}/lib/llvm/bin/clang++")
endif()
if(NOT DEFINED CMAKE_HIP_COMPILER_ROCM_ROOT)
  set(CMAKE_HIP_COMPILER_ROCM_ROOT "${ROCM_PATH}")
endif()

list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")
set(CMAKE_BUILD_RPATH "${ROCM_PATH}/lib")
set(CMAKE_INSTALL_RPATH "${ROCM_PATH}/lib")
set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)

if(DEFINED ENV{HIP_GCC_INSTALL_DIR})
  string(APPEND CMAKE_HIP_FLAGS " --gcc-install-dir=$ENV{HIP_GCC_INSTALL_DIR}")
endif()

project(hipblaslt_cluster_gemm_coverage LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES native)
endif()

find_package(hip REQUIRED)
find_package(hipblaslt REQUIRED)

add_executable(hipblaslt_cluster_gemm_coverage
               hipblaslt_cluster_gemm_coverage.hip)

if(TARGET roc::hipblaslt)
  set(_hipblaslt_lib roc::hipblaslt)
else()
  set(_hipblaslt_lib hipblaslt)
endif()
target_link_libraries(hipblaslt_cluster_gemm_coverage
                      PRIVATE hip::device ${_hipblaslt_lib})

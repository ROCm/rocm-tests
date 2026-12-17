# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.21)

if(NOT ROCM_TEST_CMAKE_MODULE_DIR)
  message(FATAL_ERROR "ROCM_TEST_CMAKE_MODULE_DIR is not set; build through the pytest builder fixture.")
endif()
list(APPEND CMAKE_MODULE_PATH "${ROCM_TEST_CMAKE_MODULE_DIR}")
include(rocm_setup)

if(NOT GPU_ARCH)
  message(FATAL_ERROR "GPU_ARCH is not set. Pass -DGPU_ARCH=<arch> (e.g. gfx1201) to cmake.")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# The .hip source is compiled as C++ with ROCm clang's "-x hip" instead of CMake's HIP language,
# which needs the hip-lang CMake package that not every ROCm install ships.
if(NOT DEFINED CMAKE_CXX_COMPILER)
  find_program(_AMDCLANGPP NAMES amdclang++
    HINTS "${ROCM_PATH}/bin" "${ROCM_PATH}/llvm/bin" "${ROCM_PATH}/lib/llvm/bin"
    NO_DEFAULT_PATH)
  if(_AMDCLANGPP)
    set(CMAKE_CXX_COMPILER "${_AMDCLANGPP}" CACHE FILEPATH "HIP-capable C++ compiler")
  endif()
endif()

project(gemm_column_major_oob LANGUAGES CXX)

find_package(hip CONFIG REQUIRED)

find_package(hipblaslt CONFIG QUIET PATHS "${ROCM_PATH}")
if(hipblaslt_FOUND)
  set(HIPBLASLT_LIBS roc::hipblaslt)
else()
  set(HIPBLASLT_LIBS hipblaslt)
  link_directories("${ROCM_PATH}/lib")
endif()

find_package(hipblas CONFIG QUIET PATHS "${ROCM_PATH}")
if(hipblas_FOUND)
  set(HIPBLAS_LIBS roc::hipblas)
else()
  set(HIPBLAS_LIBS hipblas)
endif()

set_source_files_properties(gemm_column_major_oob.hip PROPERTIES LANGUAGE CXX)
add_executable(gemm_column_major_oob gemm_column_major_oob.hip)
target_compile_options(gemm_column_major_oob PRIVATE
  -x hip -O2 "--offload-arch=${GPU_ARCH}" "--rocm-path=${ROCM_PATH}")
target_include_directories(gemm_column_major_oob PRIVATE "${ROCM_PATH}/include")
target_link_libraries(gemm_column_major_oob PRIVATE hip::host ${HIPBLASLT_LIBS} ${HIPBLAS_LIBS})

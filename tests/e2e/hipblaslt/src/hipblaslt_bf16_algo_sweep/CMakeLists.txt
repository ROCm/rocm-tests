# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.21)

if(NOT ROCM_PATH)
    message(FATAL_ERROR "ROCM_PATH is not set; build through the pytest builder fixture.")
endif()
list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")

# Device bitcode for --rocm-device-lib-path (layout varies by package)
set(ROCM_DEVICE_LIB_PATH "" CACHE PATH "Directory containing amdgcn bitcode (*.bc)")
if(NOT ROCM_DEVICE_LIB_PATH)
    foreach(_cand IN ITEMS
            "${ROCM_PATH}/lib/llvm/amdgcn/bitcode"
            "${ROCM_PATH}/llvm/amdgcn/bitcode"
            "${ROCM_PATH}/amdgcn/bitcode"
            "${ROCM_PATH}/lib/amdgcn/bitcode")
        if(EXISTS "${_cand}")
            set(ROCM_DEVICE_LIB_PATH "${_cand}" CACHE PATH "ROCm amdgcn bitcode directory" FORCE)
            break()
        endif()
    endforeach()
endif()
if(NOT ROCM_DEVICE_LIB_PATH OR NOT EXISTS "${ROCM_DEVICE_LIB_PATH}")
    message(FATAL_ERROR
        "Could not find ROCm device bitcode under '${ROCM_PATH}'. "
        "Install ROCm LLVM/device libraries or set -DROCM_DEVICE_LIB_PATH=/path/to/amdgcn/bitcode")
endif()

if(NOT CMAKE_HIP_ARCHITECTURES)
    message(FATAL_ERROR "CMAKE_HIP_ARCHITECTURES is not set. Pass -DCMAKE_HIP_ARCHITECTURES=<arch> (e.g. gfx942).")
endif()

set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} --rocm-path=${ROCM_PATH}")
set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} --rocm-device-lib-path=${ROCM_DEVICE_LIB_PATH}")

# amdclang++ (not hipcc). Override: -DCMAKE_CXX_COMPILER / -DCMAKE_HIP_COMPILER
find_program(AMDCLANG_PP NAMES amdclang++
    HINTS "${ROCM_PATH}/bin" "${ROCM_PATH}/llvm/bin" "${ROCM_PATH}/lib/llvm/bin"
    NO_DEFAULT_PATH
    REQUIRED
    DOC "ROCm amdclang++")
if(NOT DEFINED CMAKE_CXX_COMPILER)
    set(CMAKE_CXX_COMPILER "${AMDCLANG_PP}" CACHE FILEPATH "C++ compiler")
endif()
if(NOT DEFINED CMAKE_HIP_COMPILER)
    set(CMAKE_HIP_COMPILER "${AMDCLANG_PP}" CACHE FILEPATH "HIP compiler")
endif()
set(CMAKE_HIP_COMPILER_ROCM_ROOT "${ROCM_PATH}")

project(hipblaslt_bf16_algo_sweep_test LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

add_executable(${PROJECT_NAME}
    hipblaslt_test.cc
    common/common.cc
)

target_compile_definitions(${PROJECT_NAME} PRIVATE COMPILE_FOR_ROCM=1)

set_source_files_properties(
    hipblaslt_test.cc
    common/common.cc
    PROPERTIES LANGUAGE HIP)

target_include_directories(${PROJECT_NAME}
    PRIVATE
        ${ROCM_PATH}/include
        ${CMAKE_CURRENT_SOURCE_DIR}
)

find_package(hip CONFIG PATHS "${ROCM_PATH}" NO_DEFAULT_PATH QUIET)
if(TARGET hip::host)
    target_link_libraries(${PROJECT_NAME} PRIVATE hip::host)
endif()
target_link_libraries(${PROJECT_NAME} PRIVATE hipblaslt hipblas)

message(STATUS "ROCm: ${ROCM_PATH} | bitcode: ${ROCM_DEVICE_LIB_PATH} | HIP arch: ${CMAKE_HIP_ARCHITECTURES} | ${CMAKE_HIP_COMPILER}")

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.21)

project(hip-test LANGUAGES CXX)

set(CMAKE_VERBOSE_MAKEFILE ON)

# Required for find_package for HIP, rocblas, etc
list(APPEND CMAKE_MODULE_PATH
     $ENV{ROCM_PATH}/lib/cmake/hip)
list(APPEND CMAKE_PREFIX_PATH $ENV{ROCM_PATH})

# We use HIP.
find_package(HIP REQUIRED)
find_package(hip CONFIG REQUIRED)

# Print some of the important variables we want to see after find_package calls are done
message("CMAKE_MODULE_PATH: ${CMAKE_MODULE_PATH}")
message("CMAKE_PREFIX_PATH: ${CMAKE_PREFIX_PATH}")
message("HIP_CLANG_PATH: ${HIP_CLANG_PATH}")

set(TARGETS "gfx90a" CACHE STRING "List of specific machine types for library to target")

# AMD targets
foreach(target ${TARGETS})
  list(APPEND HIP_HIPCC_FLAGS "--offload-arch=${target}")
endforeach()

# This is how rocHPL designates files as HIP
set_source_files_properties(allocator.hip PROPERTIES HIP_SOURCE_PROPERTY_FORMAT TRUE)

hip_add_executable(hip_test allocator.hip)

target_link_libraries(hip_test PRIVATE hip::host)
target_compile_features(hip_test PUBLIC cxx_std_14)

set_target_properties(hip_test PROPERTIES HIP_ARCHITECTURES "${TARGETS}")

# FindHIP can build allocator.hip with CMake's HIP compiler; CMAKE_CXX_COMPILER (hipcc) builds this target.
add_executable(hip_test_cxx hip_test.cpp)

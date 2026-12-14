# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Builds the hipstdpar zero-size allocation probe in three configurations:
#   zero_size_probe_v1         --hipstdpar-interpose-alloc (default interposer)
#   zero_size_probe_v0         the same, forced to the hipMallocManaged interposer
#   zero_size_probe_reference  --hipstdpar without allocation interposition

cmake_minimum_required(VERSION 3.21)

if(NOT ROCM_TEST_CMAKE_MODULE_DIR)
  message(FATAL_ERROR "ROCM_TEST_CMAKE_MODULE_DIR is not set; build through the pytest builder fixture.")
endif()
list(APPEND CMAKE_MODULE_PATH "${ROCM_TEST_CMAKE_MODULE_DIR}")
include(rocm_setup)

project(hipstdpar_zero_size LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(GPU_ARCH)
  set(_OFFLOAD_ARCH "--offload-arch=${GPU_ARCH}")
else()
  set(_OFFLOAD_ARCH "--offload-arch=native")
endif()

# Some compiler drivers do not add the libhipcxx header directory under
# --hipstdpar. Add it last (-idirafter) so it cannot shadow thrust or rocprim.
set(_LIBHIPCXX_INCLUDE "")
foreach(_candidate "${ROCM_PATH}/include/hipccl" "${ROCM_PATH}/libhipcxx/include")
  if(EXISTS "${_candidate}/cuda/std/version" OR EXISTS "${_candidate}/hip/std/version")
    set(_LIBHIPCXX_INCLUDE "${_candidate}")
    break()
  endif()
endforeach()

function(add_probe name)
  cmake_parse_arguments(PROBE "INTERPOSE;FORCE_V0" "" "" ${ARGN})

  # -pthread: the interposer references pthread_attr_getstack even in a
  # single-threaded program.
  set(driver_flags --hipstdpar "${_OFFLOAD_ARCH}" -pthread)
  if(PROBE_INTERPOSE)
    list(APPEND driver_flags --hipstdpar-interpose-alloc)
  endif()

  add_executable(${name} zero_size_probe.cpp)
  target_compile_options(${name} PRIVATE ${driver_flags} -O2)
  if(PROBE_FORCE_V0)
    target_compile_options(${name} PRIVATE -U__HIPSTDPAR_INTERPOSE_ALLOC_V1__)
  endif()
  if(_LIBHIPCXX_INCLUDE)
    target_compile_options(${name} PRIVATE "SHELL:-idirafter ${_LIBHIPCXX_INCLUDE}")
  endif()
  target_link_options(${name} PRIVATE ${driver_flags})
endfunction()

add_probe(zero_size_probe_v1 INTERPOSE)
add_probe(zero_size_probe_v0 INTERPOSE FORCE_V0)
add_probe(zero_size_probe_reference)

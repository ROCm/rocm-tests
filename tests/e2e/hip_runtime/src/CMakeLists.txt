# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.21)

# Shared ROCm path resolution and CMAKE_PREFIX_PATH setup.
# Does NOT set compiler variables — the hipcc fallback below owns that.
if(NOT ROCM_TEST_CMAKE_MODULE_DIR)
  message(FATAL_ERROR "ROCM_TEST_CMAKE_MODULE_DIR is not set; build through the pytest builder fixture.")
endif()
list(APPEND CMAKE_MODULE_PATH "${ROCM_TEST_CMAKE_MODULE_DIR}")
include(rocm_setup)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Compiler detection: prefer what the conftest passes via -DCMAKE_CXX_COMPILER /
# -DCMAKE_HIP_COMPILER; fall back to hipcc when clang++ is not available.
# The conftest injects these as -D flags which override CACHE values below.
if(NOT CMAKE_CXX_COMPILER MATCHES "hipcc")
  set(_HIPCC "${ROCM_PATH}/bin/hipcc")
  if(EXISTS "${_HIPCC}")
    set(CMAKE_CXX_COMPILER "${_HIPCC}" CACHE FILEPATH "HIP compiler" FORCE)
  endif()
endif()

# BUILD_HOST_ONLY_TESTS and BUILD_HIP_KERNEL_TESTS allow the two conftest
# fixtures to configure and build each subset independently.
option(BUILD_HOST_ONLY_TESTS  "Build host-only (driver-API) tests"  ON)
option(BUILD_HIP_KERNEL_TESTS "Build HIP-kernel (offload) tests"    ON)
# Opt-in kernel binaries built by their own dedicated fixtures (default OFF so
# the existing subset fixtures above are unaffected).
option(BUILD_DEVICE_ALLOC_TEST   "Build device_side_alloc"      OFF)
option(BUILD_MULTI_INSTANCE_TEST "Build hip_multi_instance_app" OFF)
option(BUILD_CONCURRENT_MEM_TEST "Build concurrent_mem"         OFF)

# Windows: the HIP SDK has no CMake HIP language support, so the binaries below
# are built with hipcc directly through the shared helper. Only the binaries
# ported to Windows are defined here; the rest of this file is the unchanged
# Linux build.
if(CMAKE_HOST_WIN32)
  project(hip_runtime_tests LANGUAGES NONE)
  include(hipcc_windows)

  if(BUILD_HOST_ONLY_TESTS)
    rocm_win_hipcc_exe(hip_invalid_codeobject_load_test hip_invalid_codeobject_load_test.cpp)
  endif()
  if(BUILD_HIP_KERNEL_TESTS)
    rocm_win_hipcc_exe(multi_stream_serialization multi_stream_serialization.cpp)
  endif()
  if(BUILD_DEVICE_ALLOC_TEST)
    rocm_win_hipcc_exe(device_side_alloc device_side_alloc.cpp)
  endif()
  if(BUILD_CONCURRENT_MEM_TEST)
    rocm_win_hipcc_exe(concurrent_mem concurrent_mem.cc)
    # 60 s, 4 threads, 5 MiB chunks. Run with: ctest -C Debug -R rocm_concurrent_mem_test
    enable_testing()
    add_test(NAME rocm_concurrent_mem_test
             COMMAND "${CMAKE_CURRENT_BINARY_DIR}/concurrent_mem.exe" 60 4 5242880)
  endif()
  return()
endif()

# The HIP language is only needed when building kernel tests.
# Declaring it unconditionally causes cmake to require HIP_ARCHITECTURES even
# for the host-only target, which fails when GPU_ARCH is not supplied.
if(BUILD_HIP_KERNEL_TESTS OR BUILD_DEVICE_ALLOC_TEST OR BUILD_MULTI_INSTANCE_TEST OR BUILD_CONCURRENT_MEM_TEST)
  if(NOT GPU_ARCH)
    message(FATAL_ERROR "GPU_ARCH is not set. Pass -DGPU_ARCH=<arch> (e.g. gfx942) to cmake.")
  endif()
  project(hip_runtime_tests LANGUAGES CXX HIP)
else()
  project(hip_runtime_tests LANGUAGES CXX)
endif()

find_package(hip CONFIG REQUIRED)

# driver API only — no offload-arch needed (no GPU kernels)
if(BUILD_HOST_ONLY_TESTS)
  add_executable(hip_invalid_codeobject_load_test hip_invalid_codeobject_load_test.cpp)
  target_compile_options(hip_invalid_codeobject_load_test PRIVATE -O2)
  target_link_libraries(hip_invalid_codeobject_load_test PRIVATE hip::host)
endif()

# HIP kernels — needs offload-arch
if(BUILD_HIP_KERNEL_TESTS)
  set_source_files_properties(multi_stream_serialization.cpp PROPERTIES LANGUAGE HIP)
  add_executable(multi_stream_serialization multi_stream_serialization.cpp)
  target_compile_options(multi_stream_serialization PRIVATE -O3 "--offload-arch=${GPU_ARCH}")
  target_link_libraries(multi_stream_serialization PRIVATE hip::host)
endif()

if(BUILD_DEVICE_ALLOC_TEST)
  set_source_files_properties(device_side_alloc.cpp PROPERTIES LANGUAGE HIP)
  add_executable(device_side_alloc device_side_alloc.cpp)
  target_compile_options(device_side_alloc PRIVATE -O2 "--offload-arch=${GPU_ARCH}")
  target_link_libraries(device_side_alloc PRIVATE hip::host)
endif()

if(BUILD_CONCURRENT_MEM_TEST)
  find_package(Threads REQUIRED)
  set_source_files_properties(concurrent_mem.cc PROPERTIES LANGUAGE HIP)
  add_executable(concurrent_mem concurrent_mem.cc)
  target_compile_options(concurrent_mem PRIVATE -O2 "--offload-arch=${GPU_ARCH}")
  target_link_libraries(concurrent_mem PRIVATE hip::host Threads::Threads)
  # 60 s, 4 threads, 5 MiB chunks. Run with: ctest -R rocm_concurrent_mem_test
  enable_testing()
  add_test(NAME rocm_concurrent_mem_test COMMAND concurrent_mem 60 4 5242880)
endif()

if(BUILD_MULTI_INSTANCE_TEST)
  set_source_files_properties(hip_multi_instance_app.cpp PROPERTIES LANGUAGE HIP)
  add_executable(hip_multi_instance_app hip_multi_instance_app.cpp)
  target_compile_options(hip_multi_instance_app PRIVATE -O2 "--offload-arch=${GPU_ARCH}")
  target_link_libraries(hip_multi_instance_app PRIVATE hip::host)
endif()

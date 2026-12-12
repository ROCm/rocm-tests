# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Test programs for tests/e2e/profiler: each one checks its own GPU results and prints one result line.
cmake_minimum_required(VERSION 3.21)

if(NOT ROCM_TEST_CMAKE_MODULE_DIR)
  message(FATAL_ERROR "ROCM_TEST_CMAKE_MODULE_DIR is not set; build through the pytest builder fixture.")
endif()
list(APPEND CMAKE_MODULE_PATH "${ROCM_TEST_CMAKE_MODULE_DIR}")
include(rocm_setup)

if(NOT GPU_ARCH)
  message(FATAL_ERROR "GPU_ARCH is not set. Pass -DGPU_ARCH=<arch> (e.g. gfx942) to cmake.")
endif()
set(CMAKE_HIP_ARCHITECTURES "${GPU_ARCH}")

project(profiler_tests LANGUAGES CXX HIP)

set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

# A distribution HIP package in /usr/include/hip must not shadow the headers of the ROCm under test.
include_directories(BEFORE SYSTEM "${ROCM_PATH}/include")

find_package(hip CONFIG REQUIRED)
find_package(Threads REQUIRED)
find_library(ROCPROFILER_SDK_ROCTX rocprofiler-sdk-roctx PATHS "${ROCM_PATH}/lib" NO_DEFAULT_PATH REQUIRED)

function(profiler_test_program name)
  set_source_files_properties(${ARGN} PROPERTIES LANGUAGE HIP)
  add_executable(${name} ${ARGN})
  target_compile_options(${name} PRIVATE -O2)
  target_link_libraries(${name} PRIVATE hip::host Threads::Threads)
endfunction()

profiler_test_program(interaction_probe interaction_probe.cpp)
profiler_test_program(thread_regions thread_regions.cpp)
target_link_libraries(thread_regions PRIVATE "${ROCPROFILER_SDK_ROCTX}")
profiler_test_program(attach_queues attach_queues.cpp)
profiler_test_program(attach_target attach_target.cpp)
profiler_test_program(attach_getenv_target attach_getenv_target.cpp)
profiler_test_program(att_long att_long.cpp)
profiler_test_program(cu_mask_check cu_mask_check.cpp)
# 4,096 kernels registered before main: as many HIP compiler API records as a large GPU library makes at import.
profiler_test_program(fork_child_exit fork_child_exit.cpp many_kernels.cpp)
target_compile_definitions(fork_child_exit PRIVATE NK=4096)
profiler_test_program(pmc_fixed pmc_fixed.cpp)
profiler_test_program(att_mgpu att_mgpu.cpp)
profiler_test_program(att_sel att_sel.cpp)
profiler_test_program(att_dev att_dev.cpp)
profiler_test_program(att_big att_big.cpp)
profiler_test_program(counter_dispatch counter_dispatch.cpp)
profiler_test_program(spi_streams spi_streams.cpp)
profiler_test_program(unload_wait unload_wait.cpp)
profiler_test_program(fork_flush fork_flush.cpp)

# Code object that unload_wait loads with hipModuleLoad (written next to the programs).
find_program(HIPCC_EXECUTABLE hipcc HINTS "${ROCM_PATH}/bin" REQUIRED)
add_custom_command(
  OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/unload_wait_module.hsaco"
  COMMAND "${HIPCC_EXECUTABLE}" --genco "--offload-arch=${GPU_ARCH}" -isystem "${ROCM_PATH}/include"
          "${CMAKE_CURRENT_SOURCE_DIR}/unload_wait_module.cpp" -o "${CMAKE_CURRENT_BINARY_DIR}/unload_wait_module.hsaco"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/unload_wait_module.cpp"
  VERBATIM
)
add_custom_target(unload_wait_module ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/unload_wait_module.hsaco")

# Large rocSOLVER job (LU and symmetric eigensolver); built only when this ROCm has rocSOLVER and rocBLAS.
find_package(rocsolver QUIET)
find_package(rocblas QUIET)
if(rocsolver_FOUND AND rocblas_FOUND)
  profiler_test_program(solver_big solver_big.cpp)
  target_link_libraries(solver_big PRIVATE roc::rocsolver roc::rocblas)
endif()

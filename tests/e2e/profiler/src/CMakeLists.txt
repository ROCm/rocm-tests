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

# C programs (OpenMP offload, the preload probe) use the ROCm C compiler when there is one.
if(NOT CMAKE_C_COMPILER AND EXISTS "${ROCM_PATH}/lib/llvm/bin/amdclang")
  set(CMAKE_C_COMPILER "${ROCM_PATH}/lib/llvm/bin/amdclang")
endif()

project(profiler_tests LANGUAGES C CXX HIP)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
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

# Code objects loaded with hipModuleLoad: <name>.hsaco, written next to the programs.
find_program(HIPCC_EXECUTABLE hipcc HINTS "${ROCM_PATH}/bin" REQUIRED)
function(profiler_code_object name source)
  add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${name}.hsaco"
    COMMAND "${HIPCC_EXECUTABLE}" --genco "--offload-arch=${GPU_ARCH}" -isystem "${ROCM_PATH}/include" "${source}" -o
            "${CMAKE_CURRENT_BINARY_DIR}/${name}.hsaco"
    DEPENDS "${source}"
    VERBATIM
  )
  add_custom_target(${name} ALL DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/${name}.hsaco")
endfunction()
# The module that unload_wait loads.
profiler_code_object(unload_wait_module "${CMAKE_CURRENT_SOURCE_DIR}/unload_wait_module.cpp")

# Programs a case can do without are built only when their libraries exist. Each one that is left out gets a line
# "<program>: <reason>" in skipped_programs.txt in the build directory, which the cases quote in their skip reason.
set(PROFILER_SKIPPED "")
function(profiler_skip name reason)
  message(STATUS "profiler test program ${name} not built: ${reason}")
  set(PROFILER_SKIPPED "${PROFILER_SKIPPED}${name}: ${reason}\n" PARENT_SCOPE)
endfunction()

# Large rocSOLVER job (LU and symmetric eigensolver); built only when this ROCm has rocSOLVER and rocBLAS.
find_package(rocsolver QUIET)
find_package(rocblas QUIET)
if(rocsolver_FOUND AND rocblas_FOUND)
  profiler_test_program(solver_big solver_big.cpp)
  target_link_libraries(solver_big PRIVATE roc::rocsolver roc::rocblas)
else()
  profiler_skip(solver_big "rocSOLVER or rocBLAS not found in this ROCm")
endif()

# ---------------------------------------------------------------------------------------------------------------------
# Workloads of the feature, fidelity, perturbation, stability and overhead cases. Every program prints its own result
# line(s); the usage is in the comment block at the top of each source.

# Known-count application for feature coverage (kernels, copies, markers, graphs, events, renamed kernels).
profiler_test_program(feat_app feat_app.cpp)
target_link_libraries(feat_app PRIVATE "${ROCPROFILER_SDK_ROCTX}")
# Known-count workloads for the options feat_app does not reach (nested regions, many/long/concurrent kernels, idle).
profiler_test_program(opt_app opt_app.cpp)
target_link_libraries(opt_app PRIVATE "${ROCPROFILER_SDK_ROCTX}")
# Launch, synchronize and HIP API call cost per call, with ROCTx ranges.
profiler_test_program(api_overhead_bench api_overhead_bench.cpp)
target_link_libraries(api_overhead_bench PRIVATE "${ROCPROFILER_SDK_ROCTX}")
# Known-count workload on every visible GPU, optionally inside ROCTx-selected regions (multi-GPU combinations).
profiler_test_program(combo_mgpu combo_mgpu.cpp)
target_link_libraries(combo_mgpu PRIVATE "${ROCPROFILER_SDK_ROCTX}")
profiler_test_program(cumask_filter_bench cumask_filter_bench.cpp)
profiler_test_program(prio_stream prio_stream.cpp)
profiler_test_program(stream_cycle_repro stream_cycle_repro.cpp)
profiler_test_program(mp_children mp_children.cpp)
profiler_test_program(event_wait_bench event_wait_bench.cpp)
profiler_test_program(graph_nodes graph_nodes.cpp)
profiler_test_program(s07_pending s07_pending.cpp)
profiler_test_program(hip_mem_probe hip_mem_probe.cpp)
profiler_test_program(attach_probe attach_probe.cpp)
profiler_test_program(gpu_visibility gpu_visibility.cpp)
profiler_test_program(c08_codependent c08_codependent.cpp)
profiler_test_program(s06_lcount s06_lcount.cpp)
profiler_test_program(self_time self_time.cpp)
profiler_test_program(hpc_miniapps hpc_miniapps.cpp)
profiler_test_program(hpc_solvers hpc_solvers.cpp)
profiler_test_program(um_app um_app.cpp)
profiler_test_program(vram_evict vram_evict.cpp)
profiler_test_program(graph_bench graph_bench.hip)
profiler_test_program(hyp_copy_timing hyp_copy_timing.hip)
profiler_test_program(hyp_ext_event_timing hyp_ext_event_timing.hip)
profiler_test_program(hyp_startup hyp_startup.hip)
profiler_test_program(hyp_module_load hyp_module_load.cpp)

# rocprofiler-sdk tool library (ROCP_TOOL_LIBRARIES=<build>/libdiscard_client.so): one buffer with a chosen policy.
find_library(ROCPROFILER_SDK_LIB rocprofiler-sdk PATHS "${ROCM_PATH}/lib" NO_DEFAULT_PATH REQUIRED)
set_source_files_properties(discard_client.cpp PROPERTIES LANGUAGE HIP)
add_library(discard_client SHARED discard_client.cpp)
target_compile_options(discard_client PRIVATE -O2)
target_link_libraries(discard_client PRIVATE hip::host "${ROCPROFILER_SDK_LIB}")
# LD_PRELOAD probe: prints PRELOAD_PROBE_LOADED from a constructor (<build>/libpreload_probe.so).
add_library(preload_probe SHARED preload_probe.c)

# Code objects for the module-load cases: one small module, and one with 200 kernels (k0..k199).
profiler_code_object(interaction_module "${CMAKE_CURRENT_SOURCE_DIR}/interaction_module.cpp")
set(K200_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/k200.hip")
set(K200_TEXT "")
foreach(i RANGE 199)
  string(APPEND K200_TEXT "extern \"C\" __global__ void k${i}(int*p){p[${i}]=${i};}\n")
endforeach()
file(WRITE "${K200_SOURCE}" "${K200_TEXT}")
profiler_code_object(k200 "${K200_SOURCE}")

# hipFile round trip (GPU memory to file and back); built only when this ROCm ships hipFile.
find_library(HIPFILE_LIB hipfile PATHS "${ROCM_PATH}/lib" NO_DEFAULT_PATH)
if(EXISTS "${ROCM_PATH}/include/hipfile.h" AND HIPFILE_LIB)
  profiler_test_program(hipfile_roundtrip hipfile_roundtrip.cpp)
  target_link_libraries(hipfile_roundtrip PRIVATE "${HIPFILE_LIB}")
else()
  profiler_skip(hipfile_roundtrip "hipFile (include/hipfile.h, libhipfile) not in this ROCm")
endif()

# RCCL programs: all-reduce with known counts, and the single-process multi-GPU all-reduce sweep.
find_package(rccl QUIET)
if(rccl_FOUND)
  profiler_test_program(rccl_allreduce rccl_allreduce.cpp)
  target_link_libraries(rccl_allreduce PRIVATE roc::rccl)
  profiler_test_program(s06_sweep s06_sweep.cpp)
  target_link_libraries(s06_sweep PRIVATE roc::rccl)
else()
  profiler_skip(rccl_allreduce "RCCL not found in this ROCm")
  profiler_skip(s06_sweep "RCCL not found in this ROCm")
endif()

# MPI programs (OpenMPI or another MPI found by CMake's FindMPI, usually through mpicc / mpicxx on PATH).
find_package(MPI QUIET COMPONENTS C CXX)
find_package(rocfft QUIET)
if(MPI_CXX_FOUND AND rocfft_FOUND)
  profiler_test_program(hpc_fft_mpi hpc_fft_mpi.cpp)
  target_link_libraries(hpc_fft_mpi PRIVATE MPI::MPI_CXX roc::rocfft)
elseif(NOT MPI_CXX_FOUND)
  profiler_skip(hpc_fft_mpi "no MPI (C++) found")
else()
  profiler_skip(hpc_fft_mpi "rocFFT not found in this ROCm")
endif()

# OpenMP offload programs, compiled by the ROCm C compiler (amdclang) for the GPU under test.
get_filename_component(PROFILER_C_COMPILER_NAME "${CMAKE_C_COMPILER}" NAME)
if(PROFILER_C_COMPILER_NAME STREQUAL "amdclang")
  function(profiler_openmp_program name)
    add_executable(${name} ${ARGN})
    target_compile_options(${name} PRIVATE -O2 -fopenmp "--offload-arch=${GPU_ARCH}")
    target_link_options(${name} PRIVATE -fopenmp "--offload-arch=${GPU_ARCH}" "-Wl,-rpath,${ROCM_PATH}/lib/llvm/lib")
    target_link_libraries(${name} PRIVATE m)
  endfunction()
  profiler_openmp_program(omp_app omp_app.c)
  if(MPI_C_FOUND)
    profiler_openmp_program(omp_walkers omp_walkers.c)
    target_link_libraries(omp_walkers PRIVATE MPI::MPI_C)
  else()
    profiler_skip(omp_walkers "no MPI (C) found")
  endif()
else()
  profiler_skip(omp_app "the ROCm C compiler lib/llvm/bin/amdclang was not found")
  profiler_skip(omp_walkers "the ROCm C compiler lib/llvm/bin/amdclang was not found")
endif()

# rocprofiler-sdk's rocSHMEM demo (its source ships in the ROCm install); needs rocSHMEM and MPI.
set(ROCSHMEM_DEMO_SOURCE "${ROCM_PATH}/share/rocprofiler-sdk/tests/bin/rocshmem/rocshmem.cpp")
if(EXISTS "${ROCSHMEM_DEMO_SOURCE}" AND MPI_CXX_FOUND)
  list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}/lib/rocm_sysdeps")
  find_package(hsa-runtime64 QUIET)
  find_package(rocshmem QUIET CONFIG)
endif()
if(NOT EXISTS "${ROCSHMEM_DEMO_SOURCE}")
  profiler_skip(rocshmem-demo "the rocSHMEM demo source share/rocprofiler-sdk/tests/bin/rocshmem/rocshmem.cpp is not in this ROCm")
elseif(NOT MPI_CXX_FOUND)
  profiler_skip(rocshmem-demo "no MPI (C++) found")
elseif(NOT rocshmem_FOUND OR NOT hsa-runtime64_FOUND)
  profiler_skip(rocshmem-demo "rocSHMEM (CMake package) not found in this ROCm")
else()
  add_executable(rocshmem-demo "${ROCSHMEM_DEMO_SOURCE}")
  set_source_files_properties("${ROCSHMEM_DEMO_SOURCE}" PROPERTIES LANGUAGE HIP)
  set_target_properties(rocshmem-demo PROPERTIES HIP_SEPARABLE_COMPILATION ON LINKER_LANGUAGE HIP)
  target_compile_options(rocshmem-demo PRIVATE -fgpu-rdc)
  target_link_options(rocshmem-demo PRIVATE -fgpu-rdc --hip-link)
  target_link_libraries(rocshmem-demo PRIVATE roc::rocshmem MPI::MPI_CXX hip::host)
endif()

file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/skipped_programs.txt" "${PROFILER_SKIPPED}")

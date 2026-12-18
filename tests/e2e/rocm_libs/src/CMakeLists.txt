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

if(NOT GPU_ARCH)
  message(FATAL_ERROR "GPU_ARCH is not set. Pass -DGPU_ARCH=<arch> (e.g. gfx942) to cmake.")
endif()

# Windows: the HIP SDK has no CMake HIP language support, so the binaries below
# are built with hipcc directly. Only the binaries ported to Windows are defined
# here (the rocBLAS, rocSOLVER, hipSOLVER and MIOpen workloads except hip_complex_her2); the rest of this file
# is the unchanged Linux build.
if(CMAKE_HOST_WIN32)
  project(rocm_libs_tests LANGUAGES NONE)

  find_program(HIPCC hipcc PATHS "${ROCM_PATH}/bin" NO_DEFAULT_PATH REQUIRED)

  # Some installs keep the device bitcode where clang does not look by default.
  foreach(_cand IN ITEMS
          "${ROCM_PATH}/lib/llvm/amdgcn/bitcode"
          "${ROCM_PATH}/llvm/amdgcn/bitcode"
          "${ROCM_PATH}/amdgcn/bitcode"
          "${ROCM_PATH}/lib/amdgcn/bitcode")
    if(EXISTS "${_cand}")
      set(_bitcode "${_cand}")
      break()
    endif()
  endforeach()
  if(NOT _bitcode)
    message(FATAL_ERROR "Could not find ROCm device bitcode (amdgcn/bitcode) under ${ROCM_PATH}.")
  endif()

  # Runtime DLLs go next to each exe. Windows loads the exe folder and System32
  # before PATH, and a different HIP runtime in System32 can crash.
  file(GLOB _rt_dlls "${ROCM_PATH}/bin/amdhip64*.dll" "${ROCM_PATH}/bin/amd_comgr*.dll")
  if(NOT _rt_dlls)
    message(WARNING "No amdhip64*.dll or amd_comgr*.dll found in ${ROCM_PATH}/bin.")
  endif()

  # rocm_libs_win_exe(<name> <source> <library>...)
  # Builds <name>.exe from <source> with hipcc and links the named libraries
  # through their import library (<lib>.lib or lib<lib>.dll.a) by full path.
  function(rocm_libs_win_exe name source)
    set(_import_libs "")
    foreach(_name IN LISTS ARGN)
      unset(_lib CACHE)
      find_file(_lib NAMES ${_name}.lib lib${_name}.dll.a
                HINTS "${ROCM_PATH}/lib" NO_DEFAULT_PATH)
      if(NOT _lib)
        message(FATAL_ERROR "${_name} import library not found in ${ROCM_PATH}/lib.")
      endif()
      list(APPEND _import_libs "${_lib}")
    endforeach()

    set(_exe "${CMAKE_CURRENT_BINARY_DIR}/${name}.exe")
    set(_src "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
    # "-x hip" applies to every file after it, so the libraries go after "-x none".
    add_custom_command(
      OUTPUT "${_exe}"
      COMMAND "${HIPCC}" --std=c++17 -O2 --offload-arch=${GPU_ARCH}
              "--rocm-path=${ROCM_PATH}" "--rocm-device-lib-path=${_bitcode}"
              "-I${ROCM_PATH}/include"
              -x hip "${_src}"
              -x none ${_import_libs}
              -o "${_exe}"
      DEPENDS "${_src}"
      COMMENT "Building ${name} with hipcc for ${GPU_ARCH}"
      VERBATIM)
    add_custom_target(${name} ALL DEPENDS "${_exe}")
    foreach(_dll ${_rt_dlls})
      add_custom_command(TARGET ${name} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "${CMAKE_CURRENT_BINARY_DIR}"
        VERBATIM)
    endforeach()
  endfunction()

  rocm_libs_win_exe(small_sliding_contact small_sliding_contact.cpp rocblas)
  rocm_libs_win_exe(jacobian_svd_multistream jacobian_svd_multistream.cpp hipsolver)
  rocm_libs_win_exe(equilibration_batch_kalman equilibration_batch_kalman.cpp rocblas rocsolver)
  rocm_libs_win_exe(async_mixed_precision_workflow async_mixed_precision_workflow.cpp rocblas rocsolver)
  rocm_libs_win_exe(sparse_csrrf_analysis_reuse sparse_csrrf_analysis_reuse.cpp rocblas rocsolver)
  rocm_libs_win_exe(miopen_np_nts_tensors miopen_np_nts_tensors.cpp MIOpen)
  return()
endif()

# CMAKE_HIP_ARCHITECTURES must be set before project() for the CMake HIP language
# module to initialize correctly (sets CMAKE_HIP_LINK_EXECUTABLE and related vars).
set(CMAKE_HIP_ARCHITECTURES "${GPU_ARCH}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Compiler detection: prefer what the conftest passes via -DCMAKE_CXX_COMPILER /
# -DCMAKE_HIP_COMPILER (as -D flags, those override CACHE values below);
# fall back to hipcc when clang++ is not available.
if(NOT CMAKE_CXX_COMPILER MATCHES "hipcc")
  set(_HIPCC "${ROCM_PATH}/bin/hipcc")
  if(EXISTS "${_HIPCC}")
    set(CMAKE_CXX_COMPILER "${_HIPCC}" CACHE FILEPATH "HIP compiler" FORCE)
  endif()
endif()

project(rocm_libs_tests LANGUAGES CXX HIP)

find_package(hip CONFIG REQUIRED)

find_package(hipsolver CONFIG QUIET PATHS "${ROCM_PATH}")
if(hipsolver_FOUND)
  set(HIPSOLVER_LIBS roc::hipsolver)
else()
  set(HIPSOLVER_LIBS hipsolver)
endif()

find_package(rocblas CONFIG QUIET PATHS "${ROCM_PATH}")
if(rocblas_FOUND)
  set(ROCBLAS_LIBS roc::rocblas)
else()
  set(ROCBLAS_LIBS rocblas)
endif()

find_package(rocsolver CONFIG QUIET PATHS "${ROCM_PATH}")
if(rocsolver_FOUND)
  set(ROCSOLVER_LIBS roc::rocsolver)
else()
  set(ROCSOLVER_LIBS rocsolver)
endif()

# Binary 0: HIP stream-ordered memory pool capability probe (hipMallocAsync).
# Runtime-only HIP, no math libraries; used by the hip_mempool_env fixture to
# decide whether the VM-heap workaround is needed on the target host.
set_source_files_properties(hip_mempool_probe.cpp PROPERTIES LANGUAGE HIP)
add_executable(hip_mempool_probe hip_mempool_probe.cpp)
target_compile_options(hip_mempool_probe PRIVATE -O2 "--offload-arch=${GPU_ARCH}")
target_include_directories(hip_mempool_probe PRIVATE "${ROCM_PATH}/include")
target_link_libraries(hip_mempool_probe PRIVATE hip::host)

# Binary 1: Small sliding contact TRSV (rocBLAS)
add_executable(small_sliding_contact small_sliding_contact.cpp)
target_compile_options(small_sliding_contact PRIVATE -O2 "--offload-arch=${GPU_ARCH}")
target_include_directories(small_sliding_contact PRIVATE "${ROCM_PATH}/include")
target_link_libraries(small_sliding_contact PRIVATE hip::host ${ROCBLAS_LIBS})

# Binary 2: Jacobian SVD multistream (hipSOLVER)
set_source_files_properties(jacobian_svd_multistream.cpp PROPERTIES LANGUAGE HIP)
add_executable(jacobian_svd_multistream jacobian_svd_multistream.cpp)
target_compile_options(jacobian_svd_multistream PRIVATE -O2 "--offload-arch=${GPU_ARCH}")
target_include_directories(jacobian_svd_multistream PRIVATE "${ROCM_PATH}/include")
target_link_libraries(jacobian_svd_multistream PRIVATE hip::host ${HIPSOLVER_LIBS})

# Binary 3: Equilibration / batch / Kalman workflows (rocSOLVER + rocBLAS)
add_executable(equilibration_batch_kalman equilibration_batch_kalman.cpp)
target_compile_options(equilibration_batch_kalman PRIVATE -O2 "--offload-arch=${GPU_ARCH}")
target_compile_definitions(equilibration_batch_kalman PRIVATE __HIP_PLATFORM_AMD__)
target_include_directories(equilibration_batch_kalman PRIVATE "${ROCM_PATH}/include")
target_link_libraries(equilibration_batch_kalman PRIVATE hip::host ${ROCBLAS_LIBS} ${ROCSOLVER_LIBS})

# Binary 4: Async mixed-precision LAPACK workflows (rocSOLVER + rocBLAS)
add_executable(async_mixed_precision_workflow async_mixed_precision_workflow.cpp)
target_compile_options(async_mixed_precision_workflow PRIVATE -O2 "--offload-arch=${GPU_ARCH}")
target_compile_definitions(async_mixed_precision_workflow PRIVATE __HIP_PLATFORM_AMD__)
target_include_directories(async_mixed_precision_workflow PRIVATE "${ROCM_PATH}/include")
target_link_libraries(async_mixed_precision_workflow PRIVATE hip::host ${ROCBLAS_LIBS} ${ROCSOLVER_LIBS})

# Binary 5: Sparse CSRRF analysis-reuse iterative refactorization (rocSOLVER + rocBLAS)
add_executable(sparse_csrrf_analysis_reuse sparse_csrrf_analysis_reuse.cpp)
target_compile_options(sparse_csrrf_analysis_reuse PRIVATE -O2 "--offload-arch=${GPU_ARCH}")
target_compile_definitions(sparse_csrrf_analysis_reuse PRIVATE __HIP_PLATFORM_AMD__)
target_include_directories(sparse_csrrf_analysis_reuse PRIVATE "${ROCM_PATH}/include")
target_link_libraries(sparse_csrrf_analysis_reuse PRIVATE hip::host ${ROCBLAS_LIBS} ${ROCSOLVER_LIBS})

# Binary 6: HIP complex API header — rocblas_cher2() via hipFloatComplex public API (rocBLAS)
# ROCM_MATHLIBS_API_USE_HIP_COMPLEX is defined directly in the source before the rocblas.h
# include, which is the canonical pattern for this example. No CMake compile definition needed.
# Upstream source : ROCm/rocm-libraries/blob/develop/projects/rocblas/clients/samples/example_hip_complex_her2.cpp
add_executable(hip_complex_her2 example_hip_complex_her2.cpp)
target_compile_options(hip_complex_her2 PRIVATE -O2 "--offload-arch=${GPU_ARCH}")
target_include_directories(hip_complex_her2 PRIVATE "${ROCM_PATH}/include")
target_link_libraries(hip_complex_her2 PRIVATE hip::host ${ROCBLAS_LIBS})
# Binary 6: MIOpen non-packed / non-trivially-strided (NP-NTS) tensor convolution test.
add_executable(miopen_np_nts_tensors miopen_np_nts_tensors.cpp)
# -O3 is hipcc's default optimization level.
target_compile_options(miopen_np_nts_tensors PRIVATE -O3 "--offload-arch=${GPU_ARCH}")
target_include_directories(miopen_np_nts_tensors PRIVATE "${ROCM_PATH}/include")
target_link_directories(miopen_np_nts_tensors PRIVATE "${ROCM_PATH}/lib")
target_link_libraries(miopen_np_nts_tensors PRIVATE hip::host MIOpen)

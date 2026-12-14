# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.21)

# Shared ROCm path resolution and CMAKE_PREFIX_PATH setup.
# The pytest builder fixture stages this module directory for remote builds.
if(NOT ROCM_TEST_CMAKE_MODULE_DIR)
  message(FATAL_ERROR "ROCM_TEST_CMAKE_MODULE_DIR is not set; build through the pytest builder fixture.")
endif()
list(APPEND CMAKE_MODULE_PATH "${ROCM_TEST_CMAKE_MODULE_DIR}")
include(rocm_setup)

if(NOT GPU_ARCH)
  message(FATAL_ERROR "GPU_ARCH is not set. Pass -DGPU_ARCH=<arch> (e.g. gfx942) to cmake.")
endif()

# Windows: the HIP SDK has no CMake HIP language support, so build with hipcc
# directly. The Linux build below is unchanged.
if(CMAKE_HOST_WIN32)
  project(hipblaslt_heuristic_workspace LANGUAGES NONE)

  find_program(HIPCC hipcc HINTS "${ROCM_PATH}/bin" REQUIRED)
  if(NOT EXISTS "${ROCM_PATH}/include/hipblaslt/hipblaslt.h")
    message(FATAL_ERROR "hipBLASLt headers not found under ${ROCM_PATH}/include.")
  endif()

  # The import library is hipblaslt.lib or libhipblaslt.dll.a, depending on the
  # build. Link it by full path.
  find_file(_hipblaslt_lib NAMES hipblaslt.lib libhipblaslt.dll.a
            HINTS "${ROCM_PATH}/lib" NO_DEFAULT_PATH)
  if(NOT _hipblaslt_lib)
    message(FATAL_ERROR "hipblaslt import library not found in ${ROCM_PATH}/lib.")
  endif()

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

  set(_src "${CMAKE_CURRENT_SOURCE_DIR}/hipblaslt_heuristic_workspace.hip")
  set(_exe "${CMAKE_CURRENT_BINARY_DIR}/hipblaslt-heuristic-test.exe")
  # "-x hip" applies to every file after it, so the library goes after "-x none".
  add_custom_command(
    OUTPUT "${_exe}"
    COMMAND "${HIPCC}" -O2 --offload-arch=${GPU_ARCH}
            "--rocm-path=${ROCM_PATH}" "--rocm-device-lib-path=${_bitcode}"
            "-I${ROCM_PATH}/include"
            -x hip "${_src}"
            -x none "${_hipblaslt_lib}"
            -o "${_exe}"
    DEPENDS "${_src}"
    COMMENT "Building hipblaslt-heuristic-test with hipcc for ${GPU_ARCH}"
    VERBATIM)
  add_custom_target(hipblaslt-heuristic-test ALL DEPENDS "${_exe}")

  # Windows loads the exe folder and System32 before PATH. Put the SDK runtime
  # DLLs next to the exe so a different HIP runtime in System32 is not loaded.
  file(GLOB _rt_dlls "${ROCM_PATH}/bin/amdhip64*.dll" "${ROCM_PATH}/bin/amd_comgr*.dll")
  if(NOT _rt_dlls)
    message(WARNING "No amdhip64*.dll or amd_comgr*.dll found in ${ROCM_PATH}/bin.")
  endif()
  foreach(_dll ${_rt_dlls})
    add_custom_command(TARGET hipblaslt-heuristic-test POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "${CMAKE_CURRENT_BINARY_DIR}"
      VERBATIM)
  endforeach()
  return()
endif()

# Set HIP architectures before project() so CMake's HIP language module picks it up.
set(CMAKE_HIP_ARCHITECTURES "${GPU_ARCH}")

# Compiler detection: prefer what the conftest passes via -DCMAKE_HIP_COMPILER
# (a -D flag overrides CACHE values below); fall back to searching amdclang++.
# CMAKE_CXX_COMPILER for the host side is injected by the conftest via -D as well.
if(NOT DEFINED CMAKE_HIP_COMPILER)
  find_program(_AMDCLANGPP NAMES amdclang++
    HINTS "${ROCM_PATH}/bin" "${ROCM_PATH}/llvm/bin" "${ROCM_PATH}/lib/llvm/bin"
    NO_DEFAULT_PATH)
  if(_AMDCLANGPP)
    set(CMAKE_HIP_COMPILER "${_AMDCLANGPP}" CACHE FILEPATH "HIP compiler")
  endif()
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# LANGUAGES CXX HIP: required so CMake initializes the HIP toolchain
# (CMAKE_HIP_LINK_EXECUTABLE, HIP_ARCHITECTURES, etc.)
project(hipblaslt_heuristic_workspace LANGUAGES CXX HIP)

find_package(hip CONFIG REQUIRED)

find_package(hipblaslt CONFIG QUIET PATHS "${ROCM_PATH}")
if(hipblaslt_FOUND)
  set(HIPBLASLT_LIBS roc::hipblaslt)
else()
  set(HIPBLASLT_LIBS hipblaslt)
  link_directories("${ROCM_PATH}/lib")
endif()

# No set_source_files_properties needed — the .hip extension is handled by the HIP language
add_executable(hipblaslt-heuristic-test hipblaslt_heuristic_workspace.hip)
target_compile_options(hipblaslt-heuristic-test PRIVATE -O2)
target_link_libraries(hipblaslt-heuristic-test PRIVATE hip::host ${HIPBLASLT_LIBS})
target_include_directories(hipblaslt-heuristic-test PRIVATE "${ROCM_PATH}/include")

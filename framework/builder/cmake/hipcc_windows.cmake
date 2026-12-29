# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Windows helper: build a HIP/C++ executable with hipcc.
#
# The Windows HIP SDK has no CMake HIP language support (and the Visual Studio
# generators reject it), so Windows builds call hipcc from a custom command.
# Use this from a CMakeLists.txt after ``include(rocm_setup)``:
#
#   if(CMAKE_HOST_WIN32)
#     project(my_test LANGUAGES NONE)
#     include(hipcc_windows)
#     rocm_win_hipcc_exe(my_test my_test.hip LIBS hipblaslt)
#     return()
#   endif()
#
# rocm_win_hipcc_exe(<target> <source> [STD <std>] [LIBS <name>...])
#   <target>  Target name; the executable is <build dir>/<target>.exe.
#   <source>  Source file, absolute or relative to the current source dir.
#   STD       C++ standard (default c++17).
#   LIBS      SDK libraries by base name (for example hipblaslt, hipblas).
#             Each one is resolved to <name>.lib or lib<name>.dll.a in
#             ${ROCM_PATH}/lib and linked by full path.
#
# Needs GPU_ARCH and ROCM_PATH to be set (rocm_setup and the builder fixture do this).

cmake_minimum_required(VERSION 3.21)

if(NOT GPU_ARCH)
  message(FATAL_ERROR "GPU_ARCH is not set. Pass -DGPU_ARCH=<arch> (e.g. gfx1201) to cmake.")
endif()

# Drop a cached hipcc so a build dir reused with another --rock-dir does not keep
# compiling with the first install's hipcc.
unset(ROCM_WIN_HIPCC CACHE)
find_program(ROCM_WIN_HIPCC hipcc PATHS "${ROCM_PATH}/bin" NO_DEFAULT_PATH REQUIRED)

# Some installs keep the device bitcode where clang does not look by default.
foreach(_cand IN ITEMS
        "${ROCM_PATH}/lib/llvm/amdgcn/bitcode"
        "${ROCM_PATH}/llvm/amdgcn/bitcode"
        "${ROCM_PATH}/amdgcn/bitcode"
        "${ROCM_PATH}/lib/amdgcn/bitcode")
  if(EXISTS "${_cand}")
    set(ROCM_WIN_BITCODE "${_cand}")
    break()
  endif()
endforeach()
if(NOT ROCM_WIN_BITCODE)
  message(FATAL_ERROR "Could not find ROCm device bitcode (amdgcn/bitcode) under ${ROCM_PATH}.")
endif()

# Windows loads the exe folder and System32 before PATH. Copy the SDK runtime
# DLLs next to each exe so a different HIP runtime in System32 is not loaded.
file(GLOB ROCM_WIN_RUNTIME_DLLS "${ROCM_PATH}/bin/amdhip64*.dll" "${ROCM_PATH}/bin/amd_comgr*.dll")
if(NOT ROCM_WIN_RUNTIME_DLLS)
  message(WARNING "No amdhip64*.dll or amd_comgr*.dll found in ${ROCM_PATH}/bin.")
endif()

function(rocm_win_hipcc_exe target source)
  cmake_parse_arguments(ARG "" "STD" "LIBS" ${ARGN})
  if(NOT ARG_STD)
    set(ARG_STD c++17)
  endif()

  if(IS_ABSOLUTE "${source}")
    set(_src "${source}")
  else()
    set(_src "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
  endif()
  if(NOT EXISTS "${_src}")
    message(FATAL_ERROR "Source file not found: ${_src}")
  endif()

  set(_libs "")
  foreach(_name IN LISTS ARG_LIBS)
    unset(_lib CACHE)
    find_file(_lib NAMES ${_name}.lib lib${_name}.dll.a
              HINTS "${ROCM_PATH}/lib" NO_DEFAULT_PATH)
    if(NOT _lib)
      message(FATAL_ERROR "Import library for '${_name}' not found in ${ROCM_PATH}/lib.")
    endif()
    list(APPEND _libs "${_lib}")
  endforeach()

  set(_exe "${CMAKE_CURRENT_BINARY_DIR}/${target}.exe")
  # "-x hip" applies to every file after it, so libraries go after "-x none".
  # hipcc always adds --ld-path on Windows, which clang does not use there.
  add_custom_command(
    OUTPUT "${_exe}"
    COMMAND "${ROCM_WIN_HIPCC}" -O2 -std=${ARG_STD} --offload-arch=${GPU_ARCH}
            -Wno-unused-command-line-argument
            "--rocm-path=${ROCM_PATH}" "--rocm-device-lib-path=${ROCM_WIN_BITCODE}"
            "-I${ROCM_PATH}/include"
            -x hip "${_src}"
            -x none ${_libs}
            -o "${_exe}"
    DEPENDS "${_src}"
    COMMENT "Building ${target} with hipcc for ${GPU_ARCH}"
    VERBATIM)
  add_custom_target(${target} ALL DEPENDS "${_exe}")

  foreach(_dll IN LISTS ROCM_WIN_RUNTIME_DLLS)
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "${CMAKE_CURRENT_BINARY_DIR}"
      VERBATIM)
  endforeach()
endfunction()

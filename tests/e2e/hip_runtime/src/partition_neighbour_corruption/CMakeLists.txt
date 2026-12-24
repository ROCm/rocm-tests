cmake_minimum_required(VERSION 3.21)

if(NOT DEFINED ROCM_PATH)
  if(DEFINED ENV{ROCM_PATH})
    set(ROCM_PATH "$ENV{ROCM_PATH}")
  else()
    set(ROCM_PATH "/opt/rocm")
  endif()
endif()

if(EXISTS "${ROCM_PATH}/llvm/bin/clang++")
  set(CMAKE_HIP_COMPILER "${ROCM_PATH}/llvm/bin/clang++" CACHE FILEPATH "ROCm HIP compiler")
elseif(EXISTS "${ROCM_PATH}/bin/amdclang++")
  set(CMAKE_HIP_COMPILER "${ROCM_PATH}/bin/amdclang++" CACHE FILEPATH "ROCm HIP compiler")
endif()

set(CMAKE_HIP_COMPILER_ROCM_ROOT "${ROCM_PATH}")
list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")

# gfx942 from "gfx942:sramecc+:xnack-". The colon stops the match, so the
# xnack feature is applied per target below.
if(NOT DEFINED GPU_ARCH)
  find_program(ROCMINFO rocminfo HINTS "${ROCM_PATH}/bin" ENV ROCM_PATH)
  if(ROCMINFO)
    execute_process(
      COMMAND bash -c "${ROCMINFO} | grep -oE 'gfx[0-9a-z]+' | head -1"
      OUTPUT_VARIABLE _detected
      OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(_detected)
      set(GPU_ARCH "${_detected}")
    endif()
  endif()
  if(NOT GPU_ARCH)
    set(GPU_ARCH "gfx942")
  endif()
endif()
message(STATUS "GPU_ARCH = ${GPU_ARCH}")
message(STATUS "ROCM_PATH = ${ROCM_PATH}")

set(CMAKE_HIP_ARCHITECTURES "${GPU_ARCH}" CACHE STRING "HIP offload architectures")

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

project(partition_neighbour_corruption LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 17)

find_package(hip REQUIRED)

function(pnc_hip_target target src arch)
  add_executable(${target} ${src})
  set_source_files_properties(${src} PROPERTIES LANGUAGE HIP)
  target_link_libraries(${target} PRIVATE hip::device)
  set_target_properties(${target} PROPERTIES
    HIP_ARCHITECTURES "${arch}"
    BUILD_RPATH "${ROCM_PATH}/lib;${ROCM_PATH}/lib64"
    INSTALL_RPATH "${ROCM_PATH}/lib;${ROCM_PATH}/lib64")
endfunction()

# Tenant A must carry an xnack+ code object or the loader rejects it when
# HSA_XNACK=1. Tenant B stays on the default xnack- object.
pnc_hip_target(tenant_a src/tenant_a.cpp "${GPU_ARCH}:xnack+")
pnc_hip_target(tenant_b src/tenant_b.cpp "${GPU_ARCH}")

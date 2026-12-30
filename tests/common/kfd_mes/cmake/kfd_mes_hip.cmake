# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Shared HIP project preamble for the KFD / MES tests. Include it before project().

if(NOT DEFINED ROCM_PATH)
  set(ROCM_PATH "/opt/rocm" CACHE PATH "ROCm installation prefix")
endif()

list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")

# CMake rejects the hipcc wrapper. Point it at the ROCm Clang that hipcc drives.
if(NOT DEFINED CMAKE_HIP_COMPILER AND EXISTS "${ROCM_PATH}/llvm/bin/clang++")
  set(CMAKE_HIP_COMPILER "${ROCM_PATH}/llvm/bin/clang++" CACHE FILEPATH "HIP compiler")
endif()

# The MI4XX series uses gfx1250. Override for a different offload architecture.
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES gfx1250 CACHE STRING "HIP offload architecture")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
# The HIP link uses lld, which rejects non-PIC host objects from the C++ compiler.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

cmake_minimum_required(VERSION 3.21)

# Locate ROCm. Honor ROCM_PATH env var, fall back to /opt/rocm.
if(NOT DEFINED ROCM_PATH)
    if(DEFINED ENV{ROCM_PATH})
        set(ROCM_PATH $ENV{ROCM_PATH})
    else()
        set(ROCM_PATH "/opt/rocm")
    endif()
endif()

list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}" "${ROCM_PATH}/lib/cmake")
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# HIP language via amdclang++ (CMake's HIP language support rejects the
# hipcc wrapper). Compiler must be set before project().
if(NOT DEFINED CMAKE_HIP_COMPILER)
    set(CMAKE_HIP_COMPILER "${ROCM_PATH}/llvm/bin/amdclang++")
endif()

# LANGUAGES CXX required: find_package(hip) calls FindThreads internally,
# which requires C or CXX to be active.
project(v_dot4_i32_i8_signed_semantics LANGUAGES CXX)

enable_language(HIP)

find_package(hip REQUIRED CONFIG)

# Architecture: automation passes -DGPU_ARCH=gfxXXXX at cmake time.
# v_dot4_i32_i8 / v_dot4_i32_iu8 require CDNA1+ (gfx908+) or RDNA2+ (gfx1030+).
# GCN5 (gfx906 and older) and RDNA1 (gfx1010-gfx1012) do NOT support these
# instructions and will produce an assembler error at compile time.
if(NOT DEFINED GPU_ARCH AND DEFINED ENV{GPU_ARCH})
    set(GPU_ARCH "$ENV{GPU_ARCH}")
endif()

set(_UNSUPPORTED_ARCHS gfx900 gfx902 gfx904 gfx906 gfx909
                       gfx1010 gfx1011 gfx1012)
if(DEFINED GPU_ARCH AND GPU_ARCH IN_LIST _UNSUPPORTED_ARCHS)
    message(FATAL_ERROR
        "GPU_ARCH=${GPU_ARCH} does not support v_dot4_i32_i8 / v_dot4_i32_iu8.\n"
        "Supported: CDNA1+ (gfx908, gfx90a, gfx940-gfx942, gfx950) or "
        "RDNA2+ (gfx1030+, gfx11xx, gfx12xx).")
endif()

add_executable(v_dot4_i32_i8_signed_semantics_runner
    v_dot4_i32_i8_signed_semantics.hip
)
target_link_libraries(v_dot4_i32_i8_signed_semantics_runner PRIVATE hip::device)
target_compile_options(v_dot4_i32_i8_signed_semantics_runner PRIVATE -O2)

if(DEFINED GPU_ARCH AND NOT GPU_ARCH STREQUAL "")
    target_compile_options(v_dot4_i32_i8_signed_semantics_runner PRIVATE
        --offload-arch=${GPU_ARCH}
    )
endif()

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.21)
project(container_multi_tenant LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find HIP (provided by ROCm)
find_package(hip REQUIRED)

# Auto-detect GPU architecture from installed card (fallback gfx942)
if(NOT DEFINED GPU_ARCH)
    find_program(ROCMINFO rocminfo HINTS /opt/rocm/bin ENV ROCM_PATH)
    if(ROCMINFO)
        execute_process(
            COMMAND bash -c "${ROCMINFO} | grep -oP 'gfx[0-9a-z]+' | head -1"
            OUTPUT_VARIABLE _detected OUTPUT_STRIP_TRAILING_WHITESPACE)
        if(_detected)
            set(GPU_ARCH "${_detected}")
        endif()
    endif()
    if(NOT GPU_ARCH)
        set(GPU_ARCH "gfx942")
    endif()
    message(STATUS "GPU_ARCH = ${GPU_ARCH}")
endif()

set(CMAKE_HIP_ARCHITECTURES "${GPU_ARCH}")

# Scenario 1: concurrent container workload
set_source_files_properties(gpu_tenant_workload.cpp PROPERTIES LANGUAGE HIP)
add_executable(gpu_tenant_workload gpu_tenant_workload.cpp)
target_link_libraries(gpu_tenant_workload PRIVATE hip::host)
target_compile_options(gpu_tenant_workload PRIVATE --offload-arch=${GPU_ARCH})

# Scenario 2: HIP IPC memory sharing
set_source_files_properties(hip_ipc_test.cpp PROPERTIES LANGUAGE HIP)
add_executable(hip_ipc_test hip_ipc_test.cpp)
target_compile_options(hip_ipc_test PRIVATE --offload-arch=${GPU_ARCH})
target_link_libraries(hip_ipc_test PRIVATE hip::host pthread)

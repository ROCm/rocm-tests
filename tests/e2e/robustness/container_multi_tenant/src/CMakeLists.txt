# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.21 FATAL_ERROR)
project(container_multi_tenant LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# GPU architecture target
if(NOT GPU_ARCH)
    set(GPU_ARCH "gfx90a")
endif()

# gpu_tenant_workload: multi-tenant concurrent integrity test
add_executable(gpu_tenant_workload gpu_tenant_workload.cpp)
target_compile_options(gpu_tenant_workload PRIVATE -O2)
set_target_properties(gpu_tenant_workload PROPERTIES HIP_STANDARD 17)
target_compile_definitions(gpu_tenant_workload PRIVATE __HIP_PLATFORM_AMD__)
if(HIP_COMPILER STREQUAL clang)
    target_compile_options(gpu_tenant_workload PRIVATE --offload-arch=${GPU_ARCH})
endif()

# hip_ipc_test: HIP IPC cross-process memory sharing test
add_executable(hip_ipc_test hip_ipc_test.cpp)
target_compile_options(hip_ipc_test PRIVATE -O2)
set_target_properties(hip_ipc_test PROPERTIES HIP_STANDARD 17)
target_compile_definitions(hip_ipc_test PRIVATE __HIP_PLATFORM_AMD__)
if(HIP_COMPILER STREQUAL clang)
    target_compile_options(hip_ipc_test PRIVATE --offload-arch=${GPU_ARCH})
endif()

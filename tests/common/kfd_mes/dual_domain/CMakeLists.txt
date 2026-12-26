# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.21)
include("${CMAKE_CURRENT_LIST_DIR}/../cmake/kfd_mes_hip.cmake")
project(kfd_mes_dpx_8node_dual_domain_isolation LANGUAGES CXX HIP)
find_package(hip REQUIRED CONFIG)

set(TEST_TARGET kfd_mes_dpx_8node_dual_domain_isolation)

add_executable(${TEST_TARGET}
  src/main.cpp
  src/worker.cpp
  src/topology.cpp
  src/evidence.cpp
)

target_include_directories(${TEST_TARGET} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
set_source_files_properties(src/worker.cpp PROPERTIES LANGUAGE HIP)
target_link_libraries(${TEST_TARGET} PRIVATE hip::host)
set_target_properties(${TEST_TARGET} PROPERTIES LINKER_LANGUAGE HIP)

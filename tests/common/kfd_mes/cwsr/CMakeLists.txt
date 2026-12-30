# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

# Shared build for the MES CWSR tests. Select the test with -DMES_CWSR_TEST=<name>, where <name> is a
# directory under tests/ holding that test's main.cpp and spec.hpp. The executable is named <name>.

cmake_minimum_required(VERSION 3.21)
if(NOT DEFINED MES_CWSR_TEST)
  message(FATAL_ERROR "MES_CWSR_TEST must name a directory under tests/")
endif()
if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/${MES_CWSR_TEST}/main.cpp")
  message(FATAL_ERROR "Unknown MES_CWSR_TEST '${MES_CWSR_TEST}'")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../cmake/kfd_mes_hip.cmake")
project(${MES_CWSR_TEST} LANGUAGES CXX HIP)
find_package(hip REQUIRED CONFIG)
find_library(HSA_RUNTIME_LIBRARY NAMES hsa-runtime64 PATHS "${ROCM_PATH}/lib" REQUIRED NO_DEFAULT_PATH)
set(SPIN_BUNDLE "${CMAKE_CURRENT_BINARY_DIR}/cwsr_resident_spin.hsaco")
set(SPIN_HSACO "${CMAKE_CURRENT_BINARY_DIR}/cwsr_resident_spin.gfx.hsaco")
set(SPIN_HEADER "${CMAKE_CURRENT_BINARY_DIR}/spin_hsaco.hpp")
add_custom_command(
  OUTPUT "${SPIN_HEADER}"
  COMMAND "${ROCM_PATH}/bin/hipcc" --genco --offload-arch=${CMAKE_HIP_ARCHITECTURES}
          "${CMAKE_CURRENT_SOURCE_DIR}/src/spin.hip" -o "${SPIN_BUNDLE}"
  COMMAND "${ROCM_PATH}/llvm/bin/clang-offload-bundler" -type=o
          -targets=hip-amdgcn-amd-amdhsa--${CMAKE_HIP_ARCHITECTURES}
          -input=${SPIN_BUNDLE} -output=${SPIN_HSACO} -unbundle
  COMMAND python3 -c "import pathlib; data=pathlib.Path(r'''${SPIN_HSACO}''').read_bytes(); out=pathlib.Path(r'''${SPIN_HEADER}'''); out.write_text('static const unsigned char kSpinHsaco[]={'+','.join(str(b) for b in data)+'};\\nstatic const unsigned kSpinHsacoSize=sizeof(kSpinHsaco);\\n')"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/spin.hip"
  VERBATIM)
add_library(cwsr_common STATIC src/common.cpp src/kernels.hip)
target_include_directories(cwsr_common PUBLIC include "${ROCM_PATH}/include")
target_link_libraries(cwsr_common PUBLIC hip::host)
set_source_files_properties(src/kernels.hip PROPERTIES LANGUAGE HIP)
set_target_properties(cwsr_common PROPERTIES LINKER_LANGUAGE HIP)
add_executable(${MES_CWSR_TEST} tests/${MES_CWSR_TEST}/main.cpp src/live_wave.cpp "${SPIN_HEADER}")
target_include_directories(${MES_CWSR_TEST} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" tests/${MES_CWSR_TEST})
target_link_libraries(${MES_CWSR_TEST} PRIVATE cwsr_common "${HSA_RUNTIME_LIBRARY}")
set_source_files_properties(src/live_wave.cpp PROPERTIES OBJECT_DEPENDS "${SPIN_HEADER}")
set_target_properties(${MES_CWSR_TEST} PROPERTIES LINKER_LANGUAGE HIP)
add_executable(mqd_parse_smoke src/mqd_parse_smoke.cpp)
target_link_libraries(mqd_parse_smoke PRIVATE cwsr_common)
set_target_properties(mqd_parse_smoke PROPERTIES LINKER_LANGUAGE HIP)
enable_testing()
add_test(NAME mqd_parse_smoke COMMAND mqd_parse_smoke)
add_test(NAME ${MES_CWSR_TEST}_smoke COMMAND ${MES_CWSR_TEST} --gpu-count 1 --duration-sec 5 --iterations 2 --allow-skip --log-dir "${CMAKE_CURRENT_BINARY_DIR}/ctest-logs")
set_tests_properties(${MES_CWSR_TEST}_smoke PROPERTIES TIMEOUT 360 SKIP_RETURN_CODE 77)

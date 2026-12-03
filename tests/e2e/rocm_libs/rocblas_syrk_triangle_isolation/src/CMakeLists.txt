cmake_minimum_required(VERSION 3.16)
project(rocblas_syrk_triangle_isolation CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall -Wextra")

# Find HIP
find_package(HIP REQUIRED)

# Find rocBLAS
find_package(rocblas REQUIRED)

# Find rocSOLVER (optional, but required for TC-6 and TC-9)
find_package(rocsolver QUIET)

# Enable ctest for test registration
enable_testing()

# Shared library: syrk_common
add_library(syrk_common STATIC
    syrk_common.cpp
)

target_include_directories(syrk_common PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(syrk_common PUBLIC
    roc::rocblas
)

if(rocsolver_FOUND)
    target_link_libraries(syrk_common PUBLIC
        roc::rocsolver
    )
    add_compile_definitions(HAS_ROCSOLVER)
endif()

# ============================================================================
# Global timeout configuration:
#   - Environment variable: ROCBLAS_SYRK_TEST_TIMEOUT (in seconds)
#   - CMake cache variable: ROCBLAS_SYRK_TEST_TIMEOUT (in seconds)
#   - Fallback: Per-test defaults (hardcoded in macro below)
# ============================================================================
set(ROCBLAS_SYRK_TEST_TIMEOUT "" CACHE STRING
    "Global timeout override for all tests in seconds. If set, overrides per-test defaults. Leave empty to use per-test defaults.")

# Check environment variable first
if(DEFINED ENV{ROCBLAS_SYRK_TEST_TIMEOUT})
    set(ROCBLAS_SYRK_TEST_TIMEOUT "$ENV{ROCBLAS_SYRK_TEST_TIMEOUT}")
    message(STATUS "[ROCBLAS_SYRK] Using global timeout from env: ${ROCBLAS_SYRK_TEST_TIMEOUT}s")
elseif(ROCBLAS_SYRK_TEST_TIMEOUT)
    message(STATUS "[ROCBLAS_SYRK] Using global timeout from cache: ${ROCBLAS_SYRK_TEST_TIMEOUT}s")
else()
    message(STATUS "[ROCBLAS_SYRK] Using per-test default timeouts")
endif()

# Helper macro: add test with timeout and fail patterns
# Usage: add_rocblas_syrk_test(tc_name source default_timeout_secs)
# If global timeout is set, it overrides default_timeout_secs
macro(add_rocblas_syrk_test tc_name source default_timeout_secs)
    add_executable(${tc_name} ${source})
    target_link_libraries(${tc_name} PRIVATE syrk_common)
    add_test(NAME ${tc_name} COMMAND ${tc_name} LABEL "rocblas_syrk")

    # Determine final timeout: global override > default
    set(final_timeout ${default_timeout_secs})
    if(ROCBLAS_SYRK_TEST_TIMEOUT)
        set(final_timeout ${ROCBLAS_SYRK_TEST_TIMEOUT})
    endif()

    set_tests_properties(${tc_name} PROPERTIES
        TIMEOUT ${final_timeout}
        FAIL_REGULAR_EXPRESSION "FAILED|ERROR|FAIL:|Sentinel corrupted|Mismatch|memory fault|Memory Fault|MEMORY_FAULT"
    )
endmacro()

# Test case executables with per-test default timeouts
add_rocblas_syrk_test(tc1_concurrent_triangular_syrk tc1_concurrent_triangular_syrk.cpp 30)
add_rocblas_syrk_test(tc2_canary_triangle_test tc2_canary_triangle_test.cpp 60)
add_rocblas_syrk_test(tc3_threshold_boundary_sweep tc3_threshold_boundary_sweep.cpp 30)
add_rocblas_syrk_test(tc4_path_parity_test tc4_path_parity_test.cpp 30)
add_rocblas_syrk_test(tc5_workspace_integrity tc5_workspace_integrity.cpp 30)

# TC-6 requires rocSOLVER
if(rocsolver_FOUND)
    add_rocblas_syrk_test(tc6_rocSolver_cholesky_large_k tc6_rocSolver_cholesky_large_k.cpp 30)
else()
    message(WARNING "rocSOLVER not found, skipping TC-6 (rocSolver_cholesky_large_k)")
endif()

add_rocblas_syrk_test(tc7_concurrent_stress tc7_concurrent_stress.cpp 120)
add_rocblas_syrk_test(tc8_batched_variants tc8_batched_variants.cpp 60)

# TC-9 requires rocSOLVER
if(rocsolver_FOUND)
    add_rocblas_syrk_test(tc9_rocALUTION_upstream tc9_rocALUTION_upstream.cpp 30)
else()
    message(WARNING "rocSOLVER not found, skipping TC-9 (rocALUTION_upstream)")
endif()

# Print configuration
message(STATUS "rocBLAS found: ${rocblas_FOUND}")
message(STATUS "rocSOLVER found: ${rocsolver_FOUND}")
message(STATUS "[ROCBLAS_SYRK] Test suite configured with per-test defaults + global override support")

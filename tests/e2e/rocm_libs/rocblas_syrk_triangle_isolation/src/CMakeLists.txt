cmake_minimum_required(VERSION 3.16)
project(rocblas_syrk_triangle_isolation CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -Wall -Wextra")

find_package(HIP REQUIRED)
find_package(rocblas REQUIRED)
# Optional: only the Cholesky tests need rocSOLVER.
find_package(rocsolver QUIET)

add_library(syrk_common STATIC syrk_common.cpp)
target_include_directories(syrk_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(syrk_common PUBLIC roc::rocblas)

set(SYRK_TESTS
    concurrent_overlapping_triangles
    unselected_triangle_canary
    dispatch_threshold_sweep
    dispatch_path_parity
    workspace_reuse_integrity
    concurrent_triangles_stress
    batched_syrk_isolation
)
foreach(test_name IN LISTS SYRK_TESTS)
    add_executable(${test_name} ${test_name}.cpp)
    target_link_libraries(${test_name} PRIVATE syrk_common)
endforeach()

if(rocsolver_FOUND)
    foreach(test_name IN ITEMS large_k_syrk_cholesky syrk_cholesky_solve)
        add_executable(${test_name} ${test_name}.cpp)
        target_link_libraries(${test_name} PRIVATE syrk_common roc::rocsolver)
    endforeach()
else()
    message(WARNING "rocSOLVER not found; skipping large_k_syrk_cholesky and syrk_cholesky_solve")
endif()

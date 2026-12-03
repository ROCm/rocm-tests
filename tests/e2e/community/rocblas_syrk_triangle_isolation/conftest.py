# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# pylint: disable=redefined-outer-name  # pytest fixtures naturally redefine names

"""
conftest.py -- CMake build fixtures for tests/e2e/community/rocblas_syrk_triangle_isolation/.

Builds the rocBLAS SYRK triangle isolation test suite (TC-1 through TC-9)
using CMake with rocBLAS and optional rocSOLVER dependencies.

Build output layout::

    output/test-binaries/community/rocblas_syrk_triangle_isolation/tc1_customer_reproducer
    output/test-binaries/community/rocblas_syrk_triangle_isolation/tc2_canary_triangle_test
    output/test-binaries/community/rocblas_syrk_triangle_isolation/tc3_threshold_boundary_sweep
    output/test-binaries/community/rocblas_syrk_triangle_isolation/tc4_path_parity_test
    output/test-binaries/community/rocblas_syrk_triangle_isolation/tc5_workspace_integrity
    output/test-binaries/community/rocblas_syrk_triangle_isolation/tc6_rocSolver_cholesky_large_k
        (optional, requires rocSOLVER)
    output/test-binaries/community/rocblas_syrk_triangle_isolation/tc7_concurrent_stress
    output/test-binaries/community/rocblas_syrk_triangle_isolation/tc8_batched_variants
    output/test-binaries/community/rocblas_syrk_triangle_isolation/tc9_rocALUTION_upstream
        (optional, requires rocSOLVER)
"""

from __future__ import annotations

import logging
import os
from typing import Any

import pytest

logger = logging.getLogger(__name__)

_SUBDIR = "community/rocblas_syrk_triangle_isolation"
_SRC_DIR = "tests/e2e/community/rocblas_syrk_triangle_isolation/src"


@pytest.fixture(scope="session")
def rocblas_syrk_build_dir(cmake_build_dir: Any, rock_dir: str, gpu_arch: str | None) -> str:
    """Build rocBLAS SYRK triangle isolation test suite via CMake.

    Returns the build directory path where all test binaries are located.
    rocSOLVER is auto-detected; if present, TC-6 and TC-9 are built.
    If absent, they are skipped with a CMake warning.
    """
    build_dir: str = cmake_build_dir(
        src=_SRC_DIR,
        subdir=_SUBDIR,
        rocm_path=rock_dir,
        gpu_arch=gpu_arch,
        gpu_arch_var="AMDGPU_TARGETS",
        label="community/rocblas_syrk_triangle_isolation",
    )
    logger.info("rocBLAS SYRK test suite built to: %s", build_dir)
    return build_dir


@pytest.fixture(scope="session")
def tc1_customer_reproducer_binary(rocblas_syrk_build_dir: str) -> str:
    """Return path to tc1_customer_reproducer test binary.

    Validates concurrent overlapping triangular SYRK on shared device allocation.
    """
    binary_path = os.path.join(rocblas_syrk_build_dir, "tc1_customer_reproducer")
    assert os.path.isfile(binary_path), f"Binary not found: {binary_path}"
    return binary_path


@pytest.fixture(scope="session")
def tc2_canary_triangle_test_binary(rocblas_syrk_build_dir: str) -> str:
    """Return path to tc2_canary_triangle_test test binary.

    Canary test for triangle boundary memory isolation in SYRK.
    """
    binary_path = os.path.join(rocblas_syrk_build_dir, "tc2_canary_triangle_test")
    assert os.path.isfile(binary_path), f"Binary not found: {binary_path}"
    return binary_path


@pytest.fixture(scope="session")
def tc3_threshold_boundary_sweep_binary(rocblas_syrk_build_dir: str) -> str:
    """Return path to tc3_threshold_boundary_sweep test binary.

    Sweeps SYRK k parameter thresholds to validate transition between
    algorithm paths.
    """
    binary_path = os.path.join(rocblas_syrk_build_dir, "tc3_threshold_boundary_sweep")
    assert os.path.isfile(binary_path), f"Binary not found: {binary_path}"
    return binary_path


@pytest.fixture(scope="session")
def tc4_path_parity_test_binary(rocblas_syrk_build_dir: str) -> str:
    """Return path to tc4_path_parity_test test binary.

    Validates parity between different SYRK algorithm paths (normal vs optimized).
    """
    binary_path = os.path.join(rocblas_syrk_build_dir, "tc4_path_parity_test")
    assert os.path.isfile(binary_path), f"Binary not found: {binary_path}"
    return binary_path


@pytest.fixture(scope="session")
def tc5_workspace_integrity_binary(rocblas_syrk_build_dir: str) -> str:
    """Return path to tc5_workspace_integrity test binary.

    Validates that SYRK workspace allocations do not corrupt unrelated memory.
    """
    binary_path = os.path.join(rocblas_syrk_build_dir, "tc5_workspace_integrity")
    assert os.path.isfile(binary_path), f"Binary not found: {binary_path}"
    return binary_path


@pytest.fixture(scope="session")
def tc6_rocSolver_cholesky_large_k_binary(  # noqa: N802  # pylint: disable=invalid-name
    rocblas_syrk_build_dir: str,
    rocblas_syrk_has_rocsolver: bool,
) -> str:
    """Return path to tc6_rocSolver_cholesky_large_k test binary.

    Optional: Requires rocSOLVER. Integrates SYRK output with Cholesky factorization
    on large k values.
    """
    if not rocblas_syrk_has_rocsolver:
        pytest.skip("rocSOLVER not available; TC-6 skipped")

    binary_path = os.path.join(rocblas_syrk_build_dir, "tc6_rocSolver_cholesky_large_k")
    assert os.path.isfile(binary_path), f"Binary not found: {binary_path}"
    return binary_path


@pytest.fixture(scope="session")
def tc7_concurrent_stress_binary(rocblas_syrk_build_dir: str) -> str:
    """Return path to tc7_concurrent_stress test binary.

    Stress test: 100 iterations of concurrent overlapping SYRK with
    varied scheduling order to detect race conditions.
    """
    binary_path = os.path.join(rocblas_syrk_build_dir, "tc7_concurrent_stress")
    assert os.path.isfile(binary_path), f"Binary not found: {binary_path}"
    return binary_path


@pytest.fixture(scope="session")
def tc8_batched_variants_binary(rocblas_syrk_build_dir: str) -> str:
    """Return path to tc8_batched_variants test binary.

    Validates batched and strided-batch variants of SYRK and HERK.
    """
    binary_path = os.path.join(rocblas_syrk_build_dir, "tc8_batched_variants")
    assert os.path.isfile(binary_path), f"Binary not found: {binary_path}"
    return binary_path


@pytest.fixture(scope="session")
def tc9_rocALUTION_upstream_binary(  # noqa: N802  # pylint: disable=invalid-name
    rocblas_syrk_build_dir: str,
    rocblas_syrk_has_rocsolver: bool,
) -> str:
    """Return path to tc9_rocALUTION_upstream test binary.

    Optional: Requires rocSOLVER. Validates SYRK as a building block
    for rocALUTION upstream operations.
    """
    if not rocblas_syrk_has_rocsolver:
        pytest.skip("rocSOLVER not available; TC-9 skipped")

    binary_path = os.path.join(rocblas_syrk_build_dir, "tc9_rocALUTION_upstream")
    assert os.path.isfile(binary_path), f"Binary not found: {binary_path}"
    return binary_path


@pytest.fixture(scope="session")
def rocblas_syrk_has_rocsolver(rock_dir: str) -> bool:
    """Check if rocSOLVER is available in the ROCm install.

    Returns True if rocSOLVER is detected, False otherwise.
    """
    lib_path = os.path.join(rock_dir, "lib", "librocsolver.so")
    has_rocsolver = os.path.isfile(lib_path)
    logger.info("rocSOLVER availability: %s", has_rocsolver)
    return has_rocsolver

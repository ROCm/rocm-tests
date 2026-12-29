# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# pylint: disable=redefined-outer-name  # pytest fixtures naturally redefine names

"""
CMake build fixtures for the rocBLAS SYRK triangle isolation test suite.

All test binaries come from one CMake project. The two Cholesky binaries are
only built when rocSOLVER is present in the ROCm install.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

import pytest

logger = logging.getLogger(__name__)

_SUBDIR = "rocm_libs/rocblas_syrk_triangle_isolation"
_SRC_DIR = "tests/e2e/rocm_libs/rocblas_syrk_triangle_isolation/src"


@pytest.fixture(scope="session")
def rocblas_syrk_build_dir(cmake_build_dir: Any, gpu_arch: str | None) -> str:
    """Build the suite via CMake and return the directory holding its binaries."""
    build_dir: str = cmake_build_dir(
        src=_SRC_DIR,
        subdir=_SUBDIR,
        gpu_arch=gpu_arch,
        gpu_arch_var="AMDGPU_TARGETS",
        label=_SUBDIR,
        sync_dirs=[_SRC_DIR],
        artifact="concurrent_overlapping_triangles",
    )
    logger.info("rocBLAS SYRK test suite built to: %s", build_dir)
    return build_dir


@pytest.fixture(scope="session")
def syrk_binary(rocblas_syrk_build_dir: str, built_binary: Any) -> Callable[[str], str]:
    """Return a callable that maps a test name to its verified binary path."""

    def _path(name: str) -> str:
        return str(built_binary(os.path.join(rocblas_syrk_build_dir, name), name))

    return _path


@pytest.fixture(scope="session")
def require_rocsolver(rock_dir: str, cmake_executor: Any) -> None:
    """Skip the requesting test when rocSOLVER is absent from the ROCm install."""
    library = f"{rock_dir}/lib/librocsolver.so"
    if cmake_executor is not None:
        available = cmake_executor.run(f"test -f '{library}'").ok
    else:
        available = os.path.isfile(library)
    if not available:
        pytest.skip(f"rocSOLVER not available: {library} not found")

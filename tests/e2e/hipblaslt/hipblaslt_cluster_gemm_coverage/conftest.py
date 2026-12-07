# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
conftest.py -- Build fixture for tests/e2e/hipblaslt/hipblaslt_cluster_gemm_coverage/.

Builds hipblaslt_cluster_gemm_coverage via CMake (hipBLASLt GEMM workload app).
"""

from __future__ import annotations

import os

import pytest

_SRC_DIR = "tests/e2e/hipblaslt/hipblaslt_cluster_gemm_coverage/src"
_BINARY_NAME = "hipblaslt_cluster_gemm_coverage"


@pytest.fixture(scope="session")
def _hipblaslt_cluster_cmake_build_dir(
    gpu_arch: str | None, cmake_build_dir, cmake_executor  # pylint: disable=unused-argument
) -> str:
    """Build hipblaslt_cluster_gemm_coverage via CMake; return build dir.

    Args:
        gpu_arch:            Target GPU architecture from the ``gpu_arch`` fixture.
        cmake_build_dir:     Session-scoped CMake build factory from ``builder_plugin``.
        cmake_executor:      Session-scoped ``SshExecutor`` for remote cmake; ``None`` for local.

    Returns:
        Absolute path to the CMake build directory containing the binary.
    """
    return cmake_build_dir(  # type: ignore[no-any-return]
        src=_SRC_DIR,
        subdir="hipblaslt_cluster_gemm_coverage",
        gpu_arch=gpu_arch,
        compiler_mode="optional_auto",
        label="hipblaslt_cluster_gemm_coverage",
        sync_dirs=[_SRC_DIR],
        artifact=_BINARY_NAME,
        target=_BINARY_NAME,
    )


@pytest.fixture(scope="session")
def hipblaslt_cluster_gemm_binary(_hipblaslt_cluster_cmake_build_dir: str, cmake_executor) -> str:
    """Return absolute path to the compiled hipblaslt_cluster_gemm_coverage binary.

    Args:
        _hipblaslt_cluster_cmake_build_dir: Build directory from the shared CMake fixture.
        cmake_executor:                     ``SshExecutor`` when running remotely, ``None`` for local.

    Returns:
        Absolute path to the ``hipblaslt_cluster_gemm_coverage`` binary.
    """
    binary = os.path.join(_hipblaslt_cluster_cmake_build_dir, _BINARY_NAME)
    if cmake_executor is None:
        msg = f"hipblaslt_cluster_gemm_coverage: binary not found at {binary} after build"
        assert os.path.isfile(binary), msg
    return binary

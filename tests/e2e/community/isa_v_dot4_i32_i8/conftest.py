# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
conftest.py -- Build fixtures for tests/e2e/community/isa_v_dot4_i32_i8/.

ISA regression tests validate fixes for Instruction Set Architecture (ISA) bugs
across different GPU architectures. Each binary has its own cmake_build_dir
fixture so running a single test compiles only the binary that test needs.

Build output layout::

    output/test-binaries/community/isa_v_dot4_i32_i8/v_dot4_i32_i8_signed_semantics/v_dot4_i32_i8_signed_semantics_runner
    (future: output/test-binaries/community/isa_v_dot4_i32_i8/<other_isa_defect>/<binary>)

GPU architecture is forwarded from ``--gpu-arch`` when provided.
"""

from __future__ import annotations

import logging
import os
import shutil

import pytest

logger = logging.getLogger(__name__)

_V_DOT4_SRC_DIR = "tests/e2e/community/isa_v_dot4_i32_i8/src/v_dot4_i32_i8_signed_semantics"


@pytest.fixture(scope="session")
def _v_dot4_cmake_build_dir(gpu_arch: str | None, cmake_build_dir, cmake_executor) -> str:
    """Build v_dot4_i32_i8_signed_semantics via CMake; return build directory path.

    Runs: cmake -S tests/e2e/community/isa_v_dot4_i32_i8/src/v_dot4_i32_i8_signed_semantics -B <build>
          -DGPU_ARCH=<arch> (if gpu_arch is not None)

    Validates that cmake is available locally (if not using remote nodes).

    Returns:
        Absolute path to the CMake build directory containing the binary.
    """
    if cmake_executor is None and not shutil.which("cmake"):
        pytest.skip("cmake not found in PATH — install cmake to run this test locally")

    return cmake_build_dir(
        src=_V_DOT4_SRC_DIR,
        subdir="v_dot4_i32_i8_signed_semantics",
        gpu_arch=gpu_arch,
        compiler_mode="optional_auto",
        label="v_dot4_i32_i8_signed_semantics",
        sync_dirs=[_V_DOT4_SRC_DIR],
        artifact="v_dot4_i32_i8_signed_semantics_runner",
        target="v_dot4_i32_i8_signed_semantics_runner",
    )


@pytest.fixture(scope="session")
def v_dot4_binary(_v_dot4_cmake_build_dir: str) -> str:
    """Return full path to v_dot4_i32_i8_signed_semantics_runner binary.

    Args:
        _v_dot4_cmake_build_dir: Build directory from cmake_build_dir fixture.

    Returns:
        Absolute path to the v_dot4_i32_i8_signed_semantics_runner executable.
    """
    return os.path.join(_v_dot4_cmake_build_dir, "v_dot4_i32_i8_signed_semantics_runner")

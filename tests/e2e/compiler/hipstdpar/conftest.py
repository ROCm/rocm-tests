# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""conftest.py -- CMake build fixtures for tests/e2e/compiler/hipstdpar/."""

from __future__ import annotations

import os

import pytest

from tests.e2e.compiler.hipstdpar._constants import REFERENCE_VARIANT, VARIANTS

_SRC_DIR = "tests/e2e/compiler/hipstdpar/src"
_SUBDIR = "compiler/hipstdpar"


@pytest.fixture(scope="session")
def _hipstdpar_build_dir(cmake_build_dir, gpu_arch: str | None) -> str:
    """Build the zero-size probe in every interposer configuration with the ROCm clang++.

    ``--gpu-arch`` is optional: without it the project offloads to ``native``.
    """
    build_dir: str = cmake_build_dir(
        src=_SRC_DIR,
        subdir=_SUBDIR,
        gpu_arch=gpu_arch,
        compiler_mode="auto",
        label=_SUBDIR,
        sync_dirs=[_SRC_DIR],
        artifact="zero_size_probe_v1",
    )
    return build_dir


@pytest.fixture(scope="session")
def probe_binaries(_hipstdpar_build_dir: str, built_binary) -> dict[str, str]:
    """Probe binary paths keyed by variant (``v1``, ``v0``, ``reference``)."""
    binaries: dict[str, str] = {}
    for variant in (*VARIANTS, REFERENCE_VARIANT):
        name = f"zero_size_probe_{variant}"
        binaries[variant] = built_binary(os.path.join(_hipstdpar_build_dir, name), name)
    return binaries

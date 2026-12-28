# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fixtures for the large VRAM buffer robustness test."""

import os
from pathlib import Path

import pytest

_SRC_DIR = str(Path(__file__).resolve().parent / "src")
_EXE = ".exe" if os.name == "nt" else ""


@pytest.fixture(scope="session")
def _large_vram_build_dir(gpu_arch: str | None, cmake_build_dir, require_gpu_arch_for) -> str:
    """Build ``large_vram_worker`` (HIP kernel workload; pass ``--gpu-arch``)."""
    require_gpu_arch_for("robustness/large_vram_buffer")
    return cmake_build_dir(
        src=_SRC_DIR,
        subdir="robustness/large_vram_buffer",
        gpu_arch=gpu_arch,
        compiler_mode="optional_cxx_hip",
        label="robustness/large_vram_buffer",
        sync_dirs=[_SRC_DIR],
        artifact="large_vram_worker" + _EXE,
        target="large_vram_worker",
    )


@pytest.fixture(scope="session")
def large_vram_worker_binary(_large_vram_build_dir: str, built_binary) -> str:
    """Compiled ``large_vram_worker`` binary path."""
    return built_binary(os.path.join(_large_vram_build_dir, "large_vram_worker" + _EXE), "large_vram_worker")

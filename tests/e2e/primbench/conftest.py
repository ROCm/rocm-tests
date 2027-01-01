# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fixtures for the primbench benchmark suite (hipCUB, rocThrust and rocRAND)."""

from __future__ import annotations

import pathlib

import pytest


@pytest.fixture(scope="session")
def bench_bin_dir(rock_dir: str) -> pathlib.Path:
    """Return ``<rock_dir>/bin``, where the prebuilt ``benchmark_*`` executables are installed."""
    path = pathlib.Path(rock_dir) / "bin"
    if not path.is_dir():
        pytest.fail(f"ROCm bin directory not found: {path}")
    return path

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fixtures for the rocSPARSE benchmark suite."""

from __future__ import annotations

import os
import pathlib
import shlex

import pytest

_ROCSPARSE_BENCH_BINARY = "rocsparse-bench" + (".exe" if os.name == "nt" else "")


@pytest.fixture(scope="session")
def rocsparse_bench_binary(rock_dir: str, cmake_executor) -> str:
    """Return the preinstalled ``rocsparse-bench`` client, failing when absent.

    It ships in the rocSPARSE clients package rather than being built here, so
    it is run by absolute path out of ``<rock_dir>/bin``.
    """
    binary = pathlib.Path(rock_dir) / "bin" / _ROCSPARSE_BENCH_BINARY
    reason = f"{_ROCSPARSE_BENCH_BINARY} not found at {binary} — install the rocSPARSE clients package"
    if cmake_executor is None:
        if not (binary.is_file() and os.access(binary, os.X_OK)):
            pytest.fail(reason)
    elif not cmake_executor.run(f"test -x {shlex.quote(str(binary))}").ok:
        pytest.fail(reason)
    return str(binary)


@pytest.fixture(scope="session")
def rocsparse_matrices_dir(rock_dir: str) -> str:
    """Return ``<rock_dir>/clients/matrices``, the benchmark matrices shipped with the clients package."""
    return str(pathlib.Path(rock_dir) / "clients" / "matrices")

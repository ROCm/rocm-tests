# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fixtures for the hipSOLVER benchmark suite."""

from __future__ import annotations

import os
import pathlib
import shlex

import pytest

_HIPSOLVER_BENCH_BINARY = "hipsolver-bench" + (".exe" if os.name == "nt" else "")


@pytest.fixture(scope="session")
def hipsolver_bench_binary(rock_dir: str, cmake_executor) -> str:
    """Return the preinstalled ``hipsolver-bench`` client, failing when absent.

    It ships in the hipSOLVER clients package rather than being built here, so
    it is run by absolute path out of ``<rock_dir>/bin``.
    """
    binary = pathlib.Path(rock_dir) / "bin" / _HIPSOLVER_BENCH_BINARY
    reason = f"{_HIPSOLVER_BENCH_BINARY} not found at {binary} — install the hipSOLVER clients package"
    if cmake_executor is None:
        if not (binary.is_file() and os.access(binary, os.X_OK)):
            pytest.fail(reason)
    elif not cmake_executor.run(f"test -x {shlex.quote(str(binary))}").ok:
        pytest.fail(reason)
    return str(binary)

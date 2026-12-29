# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
rocBLAS SYRK triangle isolation test suite.

SYRK writes one triangle of its output matrix. These tests check that the
written triangle is numerically correct and that nothing else changes, below and
above the k=500 dispatch threshold, across concurrent streams, and per batch item.

Each test runs one binary of the same name, built from ``src/<name>.cpp``.
"""

import shlex

import pytest


def _run_syrk_binary(target_executor, ld_path: dict, binary_path: str, name: str) -> None:
    """Execute a compiled SYRK test binary and assert that it passed."""
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} {shlex.quote(binary_path)}")

    assert result.ok, (
        f"{name} failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[-3000:]}\nstderr: {result.stderr[-1000:]}"
    )
    assert f"{name}: PASSED" in result.stdout, f"{name} did not report PASSED:\n{result.stdout[-3000:]}"


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.os.linux
@pytest.mark.runtime.fast
def test_concurrent_overlapping_triangles(target_executor, ld_path: dict, syrk_binary):
    """Lower and upper SYRK on separate streams share one matrix without corrupting it."""
    name = "concurrent_overlapping_triangles"
    _run_syrk_binary(target_executor, ld_path, syrk_binary(name), name)


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.os.linux
@pytest.mark.runtime.fast
def test_unselected_triangle_canary(target_executor, ld_path: dict, syrk_binary):
    """SYRK leaves the unselected triangle and the padding bitwise unchanged."""
    name = "unselected_triangle_canary"
    _run_syrk_binary(target_executor, ld_path, syrk_binary(name), name)


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.os.linux
@pytest.mark.runtime.fast
def test_dispatch_threshold_sweep(target_executor, ld_path: dict, syrk_binary):
    """SYRK matches the CPU reference below, at, and above the k=500 threshold."""
    name = "dispatch_threshold_sweep"
    _run_syrk_binary(target_executor, ld_path, syrk_binary(name), name)


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.os.linux
@pytest.mark.runtime.fast
def test_dispatch_path_parity(target_executor, ld_path: dict, syrk_binary):
    """One k=600 SYRK gives the same result as two accumulated k=300 SYRKs."""
    name = "dispatch_path_parity"
    _run_syrk_binary(target_executor, ld_path, syrk_binary(name), name)


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.os.linux
@pytest.mark.runtime.fast
def test_workspace_reuse_integrity(target_executor, ld_path: dict, syrk_binary):
    """Repeated SYRK calls through one handle do not leak earlier workspace data."""
    name = "workspace_reuse_integrity"
    _run_syrk_binary(target_executor, ld_path, syrk_binary(name), name)


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.os.linux
@pytest.mark.runtime.fast
def test_concurrent_triangles_stress(target_executor, ld_path: dict, syrk_binary):
    """100 concurrent lower/upper SYRK pairs stay correct in both launch orders."""
    name = "concurrent_triangles_stress"
    _run_syrk_binary(target_executor, ld_path, syrk_binary(name), name)


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.os.linux
@pytest.mark.runtime.fast
def test_batched_syrk_isolation(target_executor, ld_path: dict, syrk_binary):
    """Batched and strided-batched SYRK write the right result to each batch item."""
    name = "batched_syrk_isolation"
    _run_syrk_binary(target_executor, ld_path, syrk_binary(name), name)


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.os.linux
@pytest.mark.runtime.fast
@pytest.mark.usefixtures("require_rocsolver")
def test_large_k_syrk_cholesky(target_executor, ld_path: dict, syrk_binary):
    """rocSOLVER correctly factorizes a matrix built by a k=600 SYRK."""
    name = "large_k_syrk_cholesky"
    _run_syrk_binary(target_executor, ld_path, syrk_binary(name), name)


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.os.linux
@pytest.mark.runtime.fast
@pytest.mark.usefixtures("require_rocsolver")
def test_syrk_cholesky_solve(target_executor, ld_path: dict, syrk_binary):
    """A SYRK, Cholesky, and triangular solve pipeline recovers a known solution."""
    name = "syrk_cholesky_solve"
    _run_syrk_binary(target_executor, ld_path, syrk_binary(name), name)

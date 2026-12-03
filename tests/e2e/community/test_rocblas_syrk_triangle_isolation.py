# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_rocblas_syrk_triangle_isolation.py -- rocBLAS SYRK triangle isolation test suite.

Ported from:   https://github.com/AMD-Internal/AIGQA-Tests/tree/main/test_contents/cust_defect_tests/rocblas_syrk_triangle_isolation
Upstream ref:  AIGQA-Tests private source withheld; approval recorded
Ported on:     2026-12-03
OSS license:   MIT

Validates:
    1. TC-1: Concurrent overlapping triangular SYRK on shared device allocation (customer reproducer).
    2. TC-2: Canary test for triangle boundary memory isolation in SYRK.
    3. TC-3: Threshold boundary sweep to validate SYRK algorithm path transitions.
    4. TC-4: Parity between normal and optimized SYRK algorithm paths.
    5. TC-5: Workspace integrity — SYRK workspace allocations do not corrupt unrelated memory.
    6. TC-6: rocSOLVER Cholesky factorization with large k (requires rocSOLVER).
    7. TC-7: Concurrent stress loop — 100 iterations with varied scheduling order.
    8. TC-8: Batched and strided-batch variants of SYRK and HERK.
    9. TC-9: rocALUTION upstream operations using SYRK (requires rocSOLVER).

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/community/:
    hw.gpu, layer.math_lib, ci.nightly, e2e.stack, os.linux

Explicit markers:
    runtime.fast (TC-1–TC-6, TC-8): < 2 min
    runtime.soak (TC-7): up to 20 min stress loop
"""

import re
import shlex

import pytest


# TC-1: Customer Reproducer — Concurrent overlapping SYRK on shared allocation
@pytest.mark.runtime.fast
def test_tc1_customer_reproducer(
    target_executor,
    ld_path: dict,
    tc1_customer_reproducer_binary: str,
):
    """Execute TC-1: Customer reproducer regression test.

    Validates concurrent overlapping triangular SYRK (lower and upper) on a
    shared device allocation. This was the original customer-reported defect.
    """
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    binary = shlex.quote(tc1_customer_reproducer_binary)
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} {binary}")

    assert result.ok, (
        f"TC-1 failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert "PASSED" in result.stdout, (
        f"TC-1 did not report PASSED:\n{result.stdout[:1000]}"
    )


# TC-2: Canary Triangle Test — Triangle boundary isolation
@pytest.mark.runtime.fast
def test_tc2_canary_triangle_test(
    target_executor,
    ld_path: dict,
    tc2_canary_triangle_test_binary: str,
):
    """Execute TC-2: Canary test for triangle boundary memory isolation.

    Validates that SYRK respects triangle boundaries (upper vs lower) and does
    not corrupt regions outside the specified triangle.
    """
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    binary = shlex.quote(tc2_canary_triangle_test_binary)
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} {binary}")

    assert result.ok, (
        f"TC-2 failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert "PASSED" in result.stdout, (
        f"TC-2 did not report PASSED:\n{result.stdout[:1000]}"
    )


# TC-3: Threshold Boundary Sweep — Algorithm path transitions
@pytest.mark.runtime.fast
def test_tc3_threshold_boundary_sweep(
    target_executor,
    ld_path: dict,
    tc3_threshold_boundary_sweep_binary: str,
):
    """Execute TC-3: Threshold boundary sweep for SYRK algorithm paths.

    Sweeps k parameter across thresholds where rocBLAS may switch between
    different algorithm implementations. Validates consistency of results
    across the boundary.
    """
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    binary = shlex.quote(tc3_threshold_boundary_sweep_binary)
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} {binary}")

    assert result.ok, (
        f"TC-3 failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert "PASSED" in result.stdout, (
        f"TC-3 did not report PASSED:\n{result.stdout[:1000]}"
    )


# TC-4: Path Parity Test — Normal vs optimized algorithm parity
@pytest.mark.runtime.fast
def test_tc4_path_parity_test(
    target_executor,
    ld_path: dict,
    tc4_path_parity_test_binary: str,
):
    """Execute TC-4: Path parity test for normal vs optimized SYRK paths.

    Validates that results are numerically equivalent whether rocBLAS selects
    the normal or optimized algorithm implementation.
    """
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    binary = shlex.quote(tc4_path_parity_test_binary)
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} {binary}")

    assert result.ok, (
        f"TC-4 failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert "PASSED" in result.stdout, (
        f"TC-4 did not report PASSED:\n{result.stdout[:1000]}"
    )


# TC-5: Workspace Integrity Test — Workspace allocations do not corrupt memory
@pytest.mark.runtime.fast
def test_tc5_workspace_integrity(
    target_executor,
    ld_path: dict,
    tc5_workspace_integrity_binary: str,
):
    """Execute TC-5: Workspace integrity test.

    Validates that SYRK workspace allocations and usage do not corrupt
    unrelated device memory regions.
    """
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    binary = shlex.quote(tc5_workspace_integrity_binary)
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} {binary}")

    assert result.ok, (
        f"TC-5 failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert "PASSED" in result.stdout, (
        f"TC-5 did not report PASSED:\n{result.stdout[:1000]}"
    )


# TC-6: rocSOLVER Cholesky with Large k (optional, requires rocSOLVER)
@pytest.mark.runtime.fast
def test_tc6_rocSolver_cholesky_large_k(
    target_executor,
    ld_path: dict,
    tc6_rocSolver_cholesky_large_k_binary: str,
):
    """Execute TC-6: rocSOLVER Cholesky factorization with large k.

    Optional test that requires rocSOLVER. Validates that rocSOLVER's internal
    SYRK calls with large k values (>= 500) produce correct factorizations.
    """
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    binary = shlex.quote(tc6_rocSolver_cholesky_large_k_binary)
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} {binary}")

    assert result.ok, (
        f"TC-6 failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert "PASSED" in result.stdout, (
        f"TC-6 did not report PASSED:\n{result.stdout[:1000]}"
    )


# TC-7: Concurrent Stress Loop — High iteration count with varied scheduling
@pytest.mark.runtime.soak
def test_tc7_concurrent_stress(
    target_executor,
    ld_path: dict,
    tc7_concurrent_stress_binary: str,
):
    """Execute TC-7: Concurrent stress loop test.

    Runs 100 iterations of concurrent overlapping SYRK with alternated
    scheduling order (lower-first vs upper-first) to detect scheduling-dependent
    race conditions. This test can run up to 20 minutes.
    """
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    binary = shlex.quote(tc7_concurrent_stress_binary)
    # TC-7 stress test can take up to 20 minutes; allow 1200 second timeout
    result = target_executor.run(
        f"env LD_LIBRARY_PATH={ld} {binary}",
        timeout=1200.0,
    )

    assert result.ok, (
        f"TC-7 failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[-3000:]}\nstderr: {result.stderr[:500]}"
    )
    assert "PASSED" in result.stdout, (
        f"TC-7 did not report PASSED:\n{result.stdout[-2000:]}"
    )


# TC-8: Batched Variants Test — Batch and strided-batch SYRK/HERK
@pytest.mark.runtime.fast
def test_tc8_batched_variants(
    target_executor,
    ld_path: dict,
    tc8_batched_variants_binary: str,
):
    """Execute TC-8: Batched and strided-batch variants of SYRK and HERK.

    Validates that batched (rocblas_ssyrk_batched, rocblas_ssyrk_strided_batched)
    and Hermitian variants (HERK) produce correct results with the same
    memory isolation guarantees as the standard SYRK.
    """
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    binary = shlex.quote(tc8_batched_variants_binary)
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} {binary}")

    assert result.ok, (
        f"TC-8 failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert "PASSED" in result.stdout, (
        f"TC-8 did not report PASSED:\n{result.stdout[:1000]}"
    )


# TC-9: rocALUTION Upstream Operations (optional, requires rocSOLVER)
@pytest.mark.runtime.fast
def test_tc9_rocALUTION_upstream(
    target_executor,
    ld_path: dict,
    tc9_rocALUTION_upstream_binary: str,
):
    """Execute TC-9: rocALUTION upstream operations using SYRK.

    Optional test that requires rocSOLVER. Validates that SYRK serves as a
    correct building block for higher-level rocALUTION operations.
    """
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    binary = shlex.quote(tc9_rocALUTION_upstream_binary)
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} {binary}")

    assert result.ok, (
        f"TC-9 failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert "PASSED" in result.stdout, (
        f"TC-9 did not report PASSED:\n{result.stdout[:1000]}"
    )

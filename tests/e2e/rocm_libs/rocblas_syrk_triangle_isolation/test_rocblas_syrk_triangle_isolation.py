# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
rocBLAS SYRK triangle isolation test suite.

Validates:
    1. TC-1: Concurrent overlapping triangular SYRK on shared device allocation.
    2. TC-2: Canary test for triangle boundary memory isolation in SYRK.
    3. TC-3: Threshold boundary sweep to validate SYRK algorithm path transitions.
    4. TC-4: Parity between normal and optimized SYRK algorithm paths.
    5. TC-5: Workspace integrity — SYRK workspace allocations do not corrupt unrelated memory.
    6. TC-6: rocSOLVER Cholesky factorization with large k (requires rocSOLVER).
    7. TC-7: Concurrent stress loop — 100 iterations with varied scheduling order.
    8. TC-8: Batched and strided-batch variants of SYRK.
    9. TC-9: rocALUTION upstream operations using SYRK (requires rocSOLVER).

Markers (explicit + CATEGORY_PROFILES for tests/e2e/rocm_libs/):
    hw.gpu, layer.math_lib, ci.nightly, os.linux
    runtime.fast (TC-1 - TC-6, TC-8): < 2 min
    runtime.soak (TC-7): up to 20 min stress loop
"""

import shlex

import pytest


def _run_syrk_binary(
    target_executor,
    ld_path: dict,
    binary_path: str,
    label: str,
    timeout: float | None = None,
    tail: bool = False,
) -> None:
    """Execute a compiled rocBLAS SYRK test binary and assert it passed."""
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    binary = shlex.quote(binary_path)
    run_kwargs = {"timeout": timeout} if timeout is not None else {}
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} {binary}", **run_kwargs)

    out_snippet = result.stdout[-3000:] if tail else result.stdout[:2000]
    pass_snippet = result.stdout[-2000:] if tail else result.stdout[:1000]
    assert result.ok, f"{label} failed (exit={result.exit_code}):\nstdout: {out_snippet}\nstderr: {result.stderr[:500]}"
    assert "PASSED" in result.stdout, f"{label} did not report PASSED:\n{pass_snippet}"


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.os.linux
@pytest.mark.runtime.fast
def test_tc1_concurrent_triangular_syrk(
    target_executor,
    ld_path: dict,
    tc1_concurrent_triangular_syrk_binary: str,
):
    """Execute TC-1: Concurrent overlapping triangular SYRK on shared allocation."""
    _run_syrk_binary(target_executor, ld_path, tc1_concurrent_triangular_syrk_binary, "TC-1")


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.os.linux
@pytest.mark.runtime.fast
def test_tc2_canary_triangle_test(
    target_executor,
    ld_path: dict,
    tc2_canary_triangle_test_binary: str,
):
    """Execute TC-2: Canary test for triangle boundary memory isolation."""
    _run_syrk_binary(target_executor, ld_path, tc2_canary_triangle_test_binary, "TC-2")


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.os.linux
@pytest.mark.runtime.fast
def test_tc3_threshold_boundary_sweep(
    target_executor,
    ld_path: dict,
    tc3_threshold_boundary_sweep_binary: str,
):
    """Execute TC-3: Threshold boundary sweep for SYRK algorithm paths."""
    _run_syrk_binary(target_executor, ld_path, tc3_threshold_boundary_sweep_binary, "TC-3")


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.os.linux
@pytest.mark.runtime.fast
def test_tc4_path_parity_test(
    target_executor,
    ld_path: dict,
    tc4_path_parity_test_binary: str,
):
    """Execute TC-4: Path parity test for normal vs optimized SYRK paths."""
    _run_syrk_binary(target_executor, ld_path, tc4_path_parity_test_binary, "TC-4")


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.os.linux
@pytest.mark.runtime.fast
def test_tc5_workspace_integrity(
    target_executor,
    ld_path: dict,
    tc5_workspace_integrity_binary: str,
):
    """Execute TC-5: Workspace integrity test."""
    _run_syrk_binary(target_executor, ld_path, tc5_workspace_integrity_binary, "TC-5")


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.os.linux
@pytest.mark.runtime.fast
def test_tc6_rocSolver_cholesky_large_k(  # noqa: N802  # pylint: disable=invalid-name
    target_executor,
    ld_path: dict,
    tc6_rocSolver_cholesky_large_k_binary: str,  # pylint: disable=invalid-name
):
    """Execute TC-6: rocSOLVER Cholesky factorization with large k (requires rocSOLVER)."""
    _run_syrk_binary(target_executor, ld_path, tc6_rocSolver_cholesky_large_k_binary, "TC-6")


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.os.linux
@pytest.mark.runtime.soak
def test_tc7_concurrent_stress(
    target_executor,
    ld_path: dict,
    tc7_concurrent_stress_binary: str,
):
    """Execute TC-7: Concurrent stress loop test (up to 20 min)."""
    _run_syrk_binary(
        target_executor,
        ld_path,
        tc7_concurrent_stress_binary,
        "TC-7",
        timeout=1200.0,
        tail=True,
    )


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.os.linux
@pytest.mark.runtime.fast
def test_tc8_batched_variants(
    target_executor,
    ld_path: dict,
    tc8_batched_variants_binary: str,
):
    """Execute TC-8: Batched and strided-batch variants of SYRK."""
    _run_syrk_binary(target_executor, ld_path, tc8_batched_variants_binary, "TC-8")


@pytest.mark.hw.gpu
@pytest.mark.layer.math_lib
@pytest.mark.ci.nightly
@pytest.mark.os.linux
@pytest.mark.runtime.fast
def test_tc9_rocALUTION_upstream(  # noqa: N802  # pylint: disable=invalid-name
    target_executor,
    ld_path: dict,
    tc9_rocALUTION_upstream_binary: str,  # pylint: disable=invalid-name
):
    """Execute TC-9: rocALUTION upstream operations using SYRK (requires rocSOLVER)."""
    _run_syrk_binary(target_executor, ld_path, tc9_rocALUTION_upstream_binary, "TC-9")

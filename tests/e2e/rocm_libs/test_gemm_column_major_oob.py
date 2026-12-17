# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_gemm_column_major_oob.py -- hipBLASLt bf16 GEMM bounds regression on gfx1201.

Validates the fix for an out-of-bounds device address computed by a Tensile GEMM kernel for a
column-major B operand (transB=T) with large K on gfx1201 (RDNA4), which caused a GPU page fault
during large-model fine-tuning.

Validates:
    1. exact_repro_column_major_gemm: the reported shape (M=608, N=5376, K=21504, bf16, transB=T)
       completes with finite output.
    2. layout_tile_sweep: every transA x transB x K combination completes with finite output.
    3. guard_canary_bounds: canary regions around A, B and C stay intact and output is finite.
    4. qlora_backward_smoke: a PyTorch bf16 forward + backward + optimizer step stays finite.

Each native subtest runs as its own process so a fault in one cannot hide the others.
Only gfx1201 is supported; other architectures are skipped.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/rocm_libs/:
    hw.gpu, layer.math_lib, ci.nightly, e2e.stack, os.linux

Explicit markers:
    runtime.fast / runtime.medium
"""

import pathlib
import re
import shlex

import pytest

from tests.common.ml_provisioning.workload import workload_failure_detail

_SRC_DIR = pathlib.Path(__file__).parent / "src" / "gemm_column_major_oob"
_QLORA_SCRIPT = _SRC_DIR / "qlora_backward_smoke.py"

# Sweep dimensions in gemm_column_major_oob.cpp: transA{N,T} x transB{N,T} x K{4 values}.
_SWEEP_COMBINATIONS = 16

_FAIL_LINE_RE = re.compile(r"^Subtest \S+: FAIL$", re.MULTILINE)
_QLORA_PASSED_RE = re.compile(r"^PASSED:\s*All cases passed\s*$", re.MULTILINE)
_QLORA_FAILED_RE = re.compile(r"^FAILED:\s*(.+)$", re.MULTILINE)
_QLORA_SKIPPED_RE = re.compile(r"^SKIPPED:\s*(.+)$", re.MULTILINE)


def _run_native_subtest(target_executor, binary_cmd, binary: str, subtest: str, timeout: float):
    """Run one ``--subtest`` of the native binary and assert it exited cleanly."""
    result = target_executor.run(binary_cmd(binary, f"--subtest {subtest}"), timeout=timeout)
    assert result.ok, (
        f"gemm_column_major_oob --subtest {subtest} failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[-2000:]}\nstderr: {result.stderr[:1000]}"
    )
    assert not _FAIL_LINE_RE.search(result.stdout), f"a subtest reported FAIL:\n{result.stdout[-2000:]}"
    return result


@pytest.mark.runtime.fast
def test_exact_repro_column_major_gemm(target_executor, binary_cmd, gemm_column_major_oob_binary: str):
    """Reported shape (bf16, transB=T, K=21504) completes without a fault and with finite output."""
    result = _run_native_subtest(target_executor, binary_cmd, gemm_column_major_oob_binary, "exact_repro", 30.0)
    assert re.search(
        r"^Subtest exact_repro_column_major_gemm: PASS$", result.stdout, re.MULTILINE
    ), f"missing exact_repro PASS verdict:\n{result.stdout[-2000:]}"


@pytest.mark.runtime.medium
def test_layout_tile_sweep(target_executor, binary_cmd, gemm_column_major_oob_binary: str):
    """Every transA x transB x K combination completes without a fault and with finite output."""
    result = _run_native_subtest(target_executor, binary_cmd, gemm_column_major_oob_binary, "sweep", 300.0)
    assert re.search(
        r"^Subtest layout_tile_sweep: PASS$", result.stdout, re.MULTILINE
    ), f"missing layout_tile_sweep PASS verdict:\n{result.stdout[-2000:]}"
    assert re.search(
        rf"^layout_tile_sweep summary: {_SWEEP_COMBINATIONS} PASS, 0 FAIL$", result.stdout, re.MULTILINE
    ), f"expected all {_SWEEP_COMBINATIONS} sweep combinations to pass:\n{result.stdout[-2000:]}"


@pytest.mark.runtime.fast
def test_guard_canary_bounds(target_executor, binary_cmd, gemm_column_major_oob_binary: str):
    """Canary regions before/after A, B and C stay intact, so the GEMM performs no out-of-bounds write."""
    result = _run_native_subtest(target_executor, binary_cmd, gemm_column_major_oob_binary, "canary", 30.0)
    assert re.search(
        r"^Subtest guard_canary_bounds: PASS$", result.stdout, re.MULTILINE
    ), f"missing guard_canary_bounds PASS verdict:\n{result.stdout[-2000:]}"
    assert "Canary corruption" not in result.stderr, f"canary region corrupted:\n{result.stderr[:1000]}"


@pytest.mark.runtime.fast
def test_qlora_backward_smoke(
    require_torch, torch_python: str, target_executor, ld_path: dict, gemm_column_major_oob_arch: str
):
    """A PyTorch bf16 forward + backward + optimizer step produces finite loss and gradients."""
    # Stage the script on the node when the executor supports it (SSH); otherwise use the local path.
    executor = next(iter(target_executor))
    script = str(_QLORA_SCRIPT)
    if hasattr(executor, "upload_tree"):
        script = executor.upload_tree(str(_SRC_DIR)) + "/" + _QLORA_SCRIPT.name

    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    python = shlex.quote(torch_python)
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} {python} {shlex.quote(script)}", timeout=120)
    detail = workload_failure_detail(result, "qlora_backward_smoke")
    output = result.stdout
    skipped = _QLORA_SKIPPED_RE.search(output)
    if result.ok and skipped:
        pytest.skip(f"qlora_backward_smoke skipped: {skipped.group(1)}")

    failed = _QLORA_FAILED_RE.search(output)
    assert result.ok, (
        f"qlora_backward_smoke failed (exit={result.exit_code}): {failed.group(1) if failed else 'no FAILED line'}"
        f"{detail}\nstdout: {output[-2000:]}\nstderr: {result.stderr[-1000:]}"
    )
    assert _QLORA_PASSED_RE.search(output), f"missing 'PASSED: All cases passed' line:{detail}\n{output[-2000:]}"

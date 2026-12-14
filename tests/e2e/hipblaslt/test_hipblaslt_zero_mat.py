# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_hipblaslt_zero_mat.py -- hipBLASLt FP8/BF8 GEMM with a zero input matrix.

For ``D = alpha*A*B + beta*C`` (alpha=1, beta=0), zeroing either input makes the
product zero, so every element of the FP32 output must be exactly 0. Runs four
parametrized checks (E4M3 / E5M2 inputs x {A zero, B zero}) against the
``hipblaslt_zero_mat`` binary so a failure isolates to one dtype/operand.

``full_size`` runs the full-size scenario: E4M3 A, all-zero E5M2 B, all-zero BF16 C,
BF16 D, beta=1, transposed A, 8192x32768x1024, one algorithm, 1000 runs with D
re-poisoned before each. It runs on MI350X/MI355X (gfx950) only.

GPU architecture gate:
    hipBLASLt provides no FP8 GEMM kernels on pre-CDNA3 datacenter parts or on
    RDNA up to 3.5, so the heuristic finds no algorithm there. Those families are
    skipped rather than failed.

runtime.fast is declared explicitly; layer.math_lib is injected by the area profile.
"""

import re

import pytest

_CHECKS = ["e4m3_azero", "e4m3_bzero", "e5m2_azero", "e5m2_bzero", "full_size"]

# The full-size scenario runs on MI350X and MI355X only.
_FULL_SIZE_ARCH_PREFIX = "gfx950"
_FULL_SIZE_PASS = "PASS: All 1000 iterations produced finite exact-zero output."
_EXCEPTION_RE = re.compile(r"terminate called|std::exception")

# Listed as unsupported prefixes rather than an allowlist so a new architecture
# runs by default instead of being silently skipped.
_NO_FP8_ARCH_PREFIXES = ("gfx90", "gfx100", "gfx101", "gfx103", "gfx110", "gfx115")


@pytest.mark.ci.standard
@pytest.mark.runtime.fast
@pytest.mark.parametrize("check", _CHECKS)
def test_hipblaslt_zero_mat(
    target_executor, ld_path: dict, hipblaslt_zero_mat_binary: str, gpu_arch: str | None, check: str
):
    """FP8/BF8 GEMM with one zero operand yields an all-zero output."""
    if gpu_arch and gpu_arch.startswith(_NO_FP8_ARCH_PREFIXES):
        pytest.skip(f"hipBLASLt has no FP8 GEMM kernels on {gpu_arch}; FP8 zero-matrix check does not apply")
    if check == "full_size" and not (gpu_arch or "").startswith(_FULL_SIZE_ARCH_PREFIX):
        pytest.skip(
            f"the full-size zero-matrix scenario runs on MI350X/MI355X ({_FULL_SIZE_ARCH_PREFIX}) only, got {gpu_arch}"
        )

    ld = ld_path["LD_LIBRARY_PATH"]
    result = target_executor.run(f"env LD_LIBRARY_PATH={ld} {hipblaslt_zero_mat_binary} {check}")
    assert result.ok, (
        f"hipblaslt_zero_mat {check!r} failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert (
        f"hipblaslt_zero_mat {check}: PASSED" in result.stdout
    ), f"missing PASSED sentinel for {check!r}:\n{result.stdout[:2000]}"
    assert "FAILED" not in result.stdout, f"a check FAILED for {check!r}:\n{result.stdout[:2000]}"
    if check == "full_size":
        assert _FULL_SIZE_PASS in result.stdout, f"missing the full-size PASS line:\n{result.stdout[-2000:]}"
        output = result.stdout + result.stderr
        assert not _EXCEPTION_RE.search(output), f"exception reported:\n{output[-2000:]}"

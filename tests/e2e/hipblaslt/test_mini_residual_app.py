# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_mini_residual_app.py -- hipBLASLt GEMM beta-path zero invariant.

Validates D=0 when A=0 and C=0 across all heuristic algorithms, at the binary's
default size (M=8192, N=32768, K=1024, 1000 iterations), as the legacy QA cell
(rocmlibs-miniresidual-app) runs it. The legacy cell runs on MI parts only; Strix
APUs (gfx115x), where the default size takes over 3 minutes, keep the reduced size
M=N=512, K=256, 5 iterations.
Binary: tests/e2e/hipblaslt/src/mini_residual_app.cpp
Checks: "[PASS]" in stdout.
"""

import pytest

_APU_ARCH_PREFIX = "gfx115"
_APU_ARGS = " --M 512 --N 512 --K 256 --iters 5"


@pytest.mark.runtime.fast
def test_mini_residual_app(
    target_executor,
    ld_path: dict,
    tensile_lib_path: str,
    mini_residual_app_binary: str,
    gpu_arch: str | None,
):
    """Validate hipBLASLt GEMM beta-path zero invariant (FP8/BF16)."""
    ld = ld_path["LD_LIBRARY_PATH"]
    args = _APU_ARGS if (gpu_arch or "").startswith(_APU_ARCH_PREFIX) else ""
    result = target_executor.run(
        f"env LD_LIBRARY_PATH={ld} HIPBLASLT_TENSILE_LIBPATH={tensile_lib_path} {mini_residual_app_binary}{args}",
        timeout=600.0,
    )
    assert result.ok, (
        f"mini_residual_app failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert "[PASS]" in result.stdout, f"Expected '[PASS]' in stdout:\n{result.stdout[:2000]}"

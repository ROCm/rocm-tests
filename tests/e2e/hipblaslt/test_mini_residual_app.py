# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_mini_residual_app.py -- hipBLASLt GEMM beta-path zero invariant.

Validates D=0 when A=0 and C=0 across all heuristic algorithms, in three runs:

- ``default_size``: the binary's default size (M=8192, N=32768, K=1024, 1000
  iterations) everywhere except gfx115x APUs such as Strix Halo, where it takes
  over 3 minutes and M=N=512, K=256, 5 iterations runs instead.
- ``1024x1024x512``: M=N=1024, K=512, 10 iterations.
- ``2048x2048x1024_nonzero``: M=N=2048, K=1024, 600 iterations, the first 100
  with non-zero A and C, where D is only checked for NaN and Inf.

Binary: tests/e2e/hipblaslt/src/mini_residual_app.cpp
Checks: "[PASS]" in stdout.
"""

import pytest

_APU_ARCH_PREFIX = "gfx115"
_APU_ARGS = "--M 512 --N 512 --K 256 --iters 5"

_RUNS = [
    pytest.param("", id="default_size"),
    pytest.param("--M 1024 --N 1024 --K 512 --iters 10", id="1024x1024x512"),
    pytest.param("--M 2048 --N 2048 --K 1024 --iters 600 --nonzero_iters 100", id="2048x2048x1024_nonzero"),
]


@pytest.mark.ci.standard
@pytest.mark.runtime.fast
@pytest.mark.parametrize("args", _RUNS)
def test_mini_residual_app(
    target_executor,
    ld_path: dict,
    tensile_lib_path: str,
    mini_residual_app_binary: str,
    gpu_arch: str | None,
    args: str,
):
    """Validate hipBLASLt GEMM beta-path zero invariant (FP8/BF16)."""
    ld = ld_path["LD_LIBRARY_PATH"]
    if not args and (gpu_arch or "").startswith(_APU_ARCH_PREFIX):
        args = _APU_ARGS
    result = target_executor.run(
        f"env LD_LIBRARY_PATH={ld} HIPBLASLT_TENSILE_LIBPATH={tensile_lib_path} {mini_residual_app_binary} {args}",
        timeout=600.0,
    )
    assert result.ok, (
        f"mini_residual_app failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert "[PASS]" in result.stdout, f"Expected '[PASS]' in stdout:\n{result.stdout[:2000]}"

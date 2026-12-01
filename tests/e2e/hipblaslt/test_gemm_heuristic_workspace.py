# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_gemm_heuristic_workspace.py -- hipBLASLt workspace-constrained GEMM consistency.

Validates algorithm selection across workspace budget tiers at M=8192, the size
the legacy QA cell (rocmlibs-gemm-heuristic-algo-workspace-mem-budget-tflops-consistency)
runs. The legacy cell runs on MI parts only; Strix APUs (gfx115x), where M=8192 takes
over 7 minutes, keep the reduced size M=2048.
Binary: tests/e2e/hipblaslt/src/gemm_heuristic_workspace_budget.cpp
Checks: all three critical criteria pass (Success Rate, which includes workspace
budget compliance; High Memory Baseline; Per-Tier TFLOPS Consistency).
"""

import pytest

_APU_ARCH_PREFIX = "gfx115"


@pytest.mark.runtime.fast
def test_gemm_heuristic_workspace(
    target_executor,
    ld_path: dict,
    tensile_lib_path: str,
    gemm_heuristic_workspace_budget_binary: str,
    gpu_arch: str | None,
):
    """Validate hipBLASLt workspace budget compliance and TFLOPS consistency."""
    ld = ld_path["LD_LIBRARY_PATH"]
    m = 2048 if (gpu_arch or "").startswith(_APU_ARCH_PREFIX) else 8192
    result = target_executor.run(
        f"env LD_LIBRARY_PATH={ld}"
        f" HIPBLASLT_TENSILE_LIBPATH={tensile_lib_path}"
        f" {gemm_heuristic_workspace_budget_binary} {m}",
        timeout=600.0,
    )
    assert result.ok, (
        f"gemm_heuristic_workspace failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    verdict = result.stdout.partition("OVERALL VERDICT:")[2]
    assert (
        "Critical Criteria Passed: 3/3" in verdict
    ), f"Not all critical criteria passed:\n{(verdict or result.stdout)[-3000:]}"

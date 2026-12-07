# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_hipblaslt_cluster_gemm_coverage.py

Parametrized pytest wrapper for hipblaslt_cluster_gemm_coverage:
validates workgroup-cluster GEMM kernels in hipBLASLt across six model framework
combinations, testing cluster (CD>1) vs non-cluster (CD1_1) baseline for identical
numeric output and performance.

Binary: tests/e2e/hipblaslt/hipblaslt_cluster_gemm_coverage/src/
        hipblaslt_cluster_gemm_coverage.hip

Checks:
  - Binary executes with --subtest NAME --topology 1P4G --report {report_path}
  - JSON report status is not FAIL or SETUP_ERROR
  - Exit code is 0
"""

from __future__ import annotations

import json
import pathlib
import tempfile

import pytest

_SUBTESTS = [
    "pytorch_eager_llama3_8b",
    "vllm_llama31_70b_tp",
    "sglang_mixtral_8x7b_moe",
    "vllm_sglang_deepseek_v3_mla",
    "pytorch_inductor_flux1_dev",
    "megatron_llama31_405b_dp_tp",
]


@pytest.mark.runtime.soak  # type: ignore[attr-defined]
@pytest.mark.gpu_count(4)
@pytest.mark.e2e.stack  # type: ignore[attr-defined]
@pytest.mark.parametrize("subtest_id", _SUBTESTS, ids=_SUBTESTS)
def test_hipblaslt_cluster_gemm_coverage(
    subtest_id: str,
    target_executor,
    ld_path: dict,
    hipblaslt_cluster_gemm_binary: str,
):
    """Validate hipBLASLt cluster kernel coverage across framework model combinations.

    Runs the binary with the specified subtest against the default 1P4G topology,
    collects the JSON report, and validates that the status is not FAIL or SETUP_ERROR.

    Args:
        subtest_id:                     Subtest catalog ID (e.g. pytorch_eager_llama3_8b).
        target_executor:                Executor for running the binary.
        ld_path:                        Library path dict from builder_plugin.
        hipblaslt_cluster_gemm_binary:  Path to the compiled binary.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        report_path = str(pathlib.Path(tmpdir) / "report.json")
        ld = ld_path["LD_LIBRARY_PATH"]
        result = target_executor.run(
            f"env LD_LIBRARY_PATH={ld}"
            f" {hipblaslt_cluster_gemm_binary}"
            f" --subtest {subtest_id}"
            f" --topology 1P4G"
            f" --report {report_path}"
        )
        assert result.ok, (
            f"hipblaslt_cluster_gemm_coverage {subtest_id} failed (exit={result.exit_code}):\n"
            f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
        )

        with open(report_path, encoding="utf-8") as f:
            report = json.load(f)

        assert report.get("passed"), (
            f"Report marked as not passed for {subtest_id}. "
            f"Status: {report.get('status')}, Reasons: {report.get('reasons', [])}"
        )

        status = report.get("status")
        assert status not in ["FAIL", "SETUP_ERROR"], (
            f"Report status is {status} for {subtest_id}. " f"Reasons: {report.get('reasons', [])}"
        )

        assert status in [
            "PASS",
            "PASS_FALLBACK",
            "BLOCKED_LIB_GATE",
        ], f"Unexpected report status {status} for {subtest_id}"

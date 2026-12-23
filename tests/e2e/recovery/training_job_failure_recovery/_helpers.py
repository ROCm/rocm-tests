# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Helpers that run one scenario of the suite on the GPU node and judge its report."""

from __future__ import annotations

import json
import shlex
from typing import Any

import pytest

from tests.e2e.recovery.training_job_failure_recovery._constants import (
    REJECTED_ENV,
    SCENARIO_TIMEOUT,
    SHORT_TIMEOUT,
    TOOLS_DIR,
)


def stage_tools(target_executor) -> str:
    """Directory holding suite.py and worker.py on the node that runs them; uploaded when remote."""
    executor = next(iter(target_executor))
    if hasattr(executor, "upload_tree"):
        return str(executor.upload_tree(str(TOOLS_DIR)))
    return str(TOOLS_DIR)


def _env_prefix(rock_dir: str, ld_path: dict) -> str:
    """Shell prefix: drop the GPU-selection variables and put the ROCm tools on PATH."""
    rocm = shlex.quote(rock_dir)
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    unset = " ".join(f"-u {name}" for name in REJECTED_ENV)
    return f"env {unset} ROCM_PATH={rocm} LD_LIBRARY_PATH={ld} PATH={rocm}/bin:$PATH"


def visible_gpu_count(target_executor, torch_python: str, rock_dir: str, ld_path: dict) -> int:
    """Number of GPUs PyTorch sees on the node."""
    result = target_executor.run(
        f"{_env_prefix(rock_dir, ld_path)} {shlex.quote(torch_python)} "
        "-c 'import torch; print(torch.cuda.device_count())'",
        timeout=SHORT_TIMEOUT,
    )
    if not result.ok or not (result.stdout or "").strip():
        pytest.fail(f"could not count GPUs with PyTorch (exit={result.exit_code}):\n{result.stderr[-1000:]}")
    return int(result.stdout.strip().splitlines()[-1])


def run_scenario(target_executor, torch_python: str, rock_dir: str, ld_path: dict, scenario: str) -> dict[str, Any]:
    """Run one scenario with every GPU on the node and return its report from summary.json."""
    tools = stage_tools(target_executor)
    count = visible_gpu_count(target_executor, torch_python, rock_dir, ld_path)
    if count < 1:
        pytest.fail("PyTorch sees no GPU on the node")
    gpus = ",".join(str(index) for index in range(count))
    made = target_executor.run("mktemp -d /tmp/tjfr.XXXXXX", timeout=SHORT_TIMEOUT)
    assert made.ok, f"could not create a scratch directory (exit={made.exit_code})"
    workdir = made.stdout.strip().splitlines()[-1]
    try:
        run = target_executor.run(
            f"{_env_prefix(rock_dir, ld_path)} {shlex.quote(torch_python)} {shlex.quote(tools + '/suite.py')} "
            f"--scenario {scenario} --gpus {gpus} --workdir {shlex.quote(workdir)}",
            timeout=SCENARIO_TIMEOUT,
        )
        summary = target_executor.run(f"cat {shlex.quote(workdir + '/summary.json')}", timeout=SHORT_TIMEOUT)
        if not summary.ok:
            pytest.fail(
                f"{scenario}: the suite wrote no summary (exit={run.exit_code}):\n"
                f"stdout: {run.stdout[-3000:]}\nstderr: {run.stderr[-1000:]}"
            )
        return json.loads(summary.stdout)["reports"][0]
    finally:
        target_executor.run(f"rm -rf {shlex.quote(workdir)}", timeout=SHORT_TIMEOUT)


def check_report(report: dict[str, Any], scenario: str) -> None:
    """Pass on PASS, skip on SKIP (XGMI-linked GPU), and fail with the failed checks otherwise."""
    status = report.get("status")
    if status == "SKIP":
        pytest.skip(report.get("reason", f"{scenario} skipped"))
    if status != "PASS":
        failed = [name for name, ok in report.get("checks", {}).items() if not ok]
        pytest.fail(f"{scenario} {status}: {report.get('reason', 'no reason given')}\nfailed checks: {failed}")

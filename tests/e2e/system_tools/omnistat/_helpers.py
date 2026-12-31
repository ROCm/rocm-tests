# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Helpers that stage and run Omnistat system-test actions on the target node."""

from __future__ import annotations

import json
import shlex
from typing import Any

import pytest

from tests.e2e.system_tools.omnistat._constants import PREP_TIMEOUT, TEST_TIMEOUT, TOOLS_DIR

_RESULT_PREFIX = "OMNISTAT_RESULT "


def stage_tools(target_executor) -> str:
    """Return the tools directory on the node running the test, uploading when remote."""
    executor = next(iter(target_executor))
    if hasattr(executor, "upload_tree"):
        return str(executor.upload_tree(str(TOOLS_DIR)))
    return str(TOOLS_DIR)


def _env_prefix(rock_dir: str, ld_path: dict) -> str:
    """Shell prefix placing ROCm tools and libraries on PATH and LD_LIBRARY_PATH."""
    rocm = shlex.quote(rock_dir)
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    return f"ROCM_PATH={rocm} LD_LIBRARY_PATH={ld} PATH={rocm}/bin:$PATH"


def run_action(
    target_executor,
    rock_dir: str,
    ld_path: dict,
    action: str,
    *,
    timeout: float = TEST_TIMEOUT,
) -> dict[str, Any]:
    """Run one action in tools/omnistat_runner.py on the target node and parse its JSON result."""
    tools = stage_tools(target_executor)
    cmd = (
        f"{_env_prefix(rock_dir, ld_path)} python3 {shlex.quote(tools + '/omnistat_runner.py')} "
        f"--rocm {shlex.quote(rock_dir)} --action {shlex.quote(action)}"
    )
    res = target_executor.run(cmd, timeout=timeout)
    for line in reversed((res.stdout or "").splitlines()):
        if line.startswith(_RESULT_PREFIX):
            return json.loads(line[len(_RESULT_PREFIX) :])
    pytest.fail(
        f"omnistat_runner --action {action} produced no result (exit={res.exit_code}):\n"
        f"stdout: {(res.stdout or '')[-1500:]}\nstderr: {(res.stderr or '')[-1000:]}"
    )
    return {}


def ensure_prepared(target_executor, rock_dir: str, ld_path: dict) -> None:
    """Ensure the pinned Omnistat 1.16.0 wheel, trace library, and VictoriaMetrics are ready."""
    report = run_action(target_executor, rock_dir, ld_path, "prepare", timeout=PREP_TIMEOUT)
    check_status(report, "prepare")


def check_status(report: dict[str, Any], label: str) -> None:
    """Pass on PASS, skip on SKIP, and fail with the reported reason otherwise."""
    status = report.get("status")
    if status == "SKIP":
        pytest.skip(report.get("reason", f"{label} skipped"))
    if status != "PASS":
        pytest.fail(f"{label} {status}: {report.get('reason', 'no reason given')}")


def check_subtest(bundle: dict[str, Any], name: str) -> None:
    """Judge one subtest entry inside a bundled ST-01/ST-04 report."""
    if bundle.get("status") in ("SKIP", "FAIL"):
        check_status(bundle, name)
    subtests = bundle.get("subtests") or {}
    if name not in subtests:
        pytest.fail(f"{name}: missing from runner report")
    check_status(subtests[name], name)

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Helpers that run the ROCgdb sessions on the GPU node and judge their report."""

from __future__ import annotations

import json
import shlex
from typing import Any

import pytest

from tests.e2e.system_tools.rocgdb_hostcall._constants import (
    KERNEL_SOURCE,
    RESULT_PREFIX,
    RUNNER_TIMEOUT,
    TOOLS_DIR,
)


def printf_line() -> int:
    """Line number of the kernel printf, where ROCgdb sets its breakpoint."""
    lines = KERNEL_SOURCE.read_text(encoding="utf-8").splitlines()
    marked = [number for number, text in enumerate(lines, 1) if "printf(" in text and "HC_PRINTF_LINE" in text]
    assert len(marked) == 1, f"expected one HC_PRINTF_LINE printf in {KERNEL_SOURCE.name}, found {len(marked)}"
    return marked[0]


def stage_tools(target_executor) -> str:
    """Return the tools directory on the node running the test, uploading it when remote."""
    executor = next(iter(target_executor))
    if hasattr(executor, "upload_tree"):
        return str(executor.upload_tree(str(TOOLS_DIR)))
    return str(TOOLS_DIR)


def run_sessions(target_executor, binary: str, rock_dir: str, ld_path: dict, mode: str) -> dict[str, Any]:
    """Run the breakpoint, SIGINT and interrupt sessions in one ring buffer mode and return the report."""
    runner = shlex.quote(stage_tools(target_executor) + "/rocgdb_runner.py")
    rocm = shlex.quote(rock_dir)
    result = target_executor.run(
        f"env ROCM_PATH={rocm} LD_LIBRARY_PATH={shlex.quote(ld_path['LD_LIBRARY_PATH'])} python3 {runner} "
        f"--mode {mode} --binary {shlex.quote(binary)} --rocm {rocm} --printf-line {printf_line()}",
        timeout=RUNNER_TIMEOUT,
    )
    reports = [line for line in (result.stdout or "").splitlines() if line.startswith(RESULT_PREFIX)]
    if not result.ok or len(reports) != 1:
        pytest.fail(
            f"the ROCgdb runner gave {len(reports)} report(s) (exit={result.exit_code}):\n"
            f"stdout: {(result.stdout or '')[-3000:]}\nstderr: {(result.stderr or '')[-1000:]}"
        )
    return json.loads(reports[0][len(RESULT_PREFIX) :])


def check_report(report: dict[str, Any]) -> None:
    """Skip on SKIP, fail with every failed check, and require all three sessions to have been judged."""
    if report["status"] == "SKIP":
        pytest.skip(report["reason"])
    failed = [f"{c['session']}: {c['name']} - {c['detail']}" for c in report["checks"] if not c["ok"]]
    if report["status"] != "PASS" or failed:
        excerpts = "\n".join(f"--- {name}\n{text}" for name, text in report["excerpts"].items())
        pytest.fail("\n".join([f"{report['status']}: {report['reason']}", *failed, excerpts]))
    judged = {c["session"] for c in report["checks"]}
    missing = {"breakpoint", "sigint", "interrupt", "health"} - judged
    assert not missing, f"no checks were reported for: {sorted(missing)}"

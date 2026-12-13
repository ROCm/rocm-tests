# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""MES CWSR run shapes and report.json verification, built on the generic KFD / MES steps."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
import shlex

import pytest

from tests.common.kfd_mes.constants import (
    EXIT_SKIP,
    MULTI_GPU_COUNT,
    QUALIFY_DURATION_SEC,
    QUALIFY_TIMEOUT_SECS,
)
from tests.common.kfd_mes.steps import KfdMesSpec, privilege_prefix, run_logged_binary

SMOKE_DURATION_SEC = 30
SMOKE_ITERATIONS = 10
SMOKE_TIMEOUT_SECS = 900.0
QUALIFY_ITERATIONS = 10000
CTEST_TIMEOUT_SECS = 900.0
ARTIFACTS = ("report.json", "mqd_stress.txt", "evidence.txt")

_QUEUE_CLEANUP_ROW = re.compile(r"Queue cleanup check\s*:\s*(\[\w+\])")
_PASSED_ROW = r"{name}\s*\.+\s*Passed"
_SKIPPED_ROW = r"{name}\s*\.+\s*(?:\*+)?Skipped"


@dataclass(frozen=True)
class RunShape:
    """Command-line shape of one binary run."""

    gpu_count: int
    duration_sec: int
    iterations: int
    timeout: float
    qualify: bool = False

    @property
    def allow_skip(self) -> bool:
        """A qualification run must fail, not skip, on an unsupported topology."""
        return not self.qualify


def smoke_shape(gpu_count: int) -> RunShape:
    """Smoke run on ``gpu_count`` physical GPUs; an unsupported topology skips."""
    return RunShape(gpu_count, SMOKE_DURATION_SEC, SMOKE_ITERATIONS, SMOKE_TIMEOUT_SECS)


def qualify_shape() -> RunShape:
    """Qualification run on four physical GPUs; an unsupported topology fails."""
    return RunShape(MULTI_GPU_COUNT, QUALIFY_DURATION_SEC, QUALIFY_ITERATIONS, QUALIFY_TIMEOUT_SECS, qualify=True)


def run_ctest(target_executor, ld_path: dict, build_dir: str, spec: KfdMesSpec) -> None:
    """Run ctest in the build tree and require the host parser fixture to pass.

    The GPU smoke entry may report a skip (ctest skip code 77): that skips the test only after
    the host-only fixture has been verified.
    """
    sudo = privilege_prefix(target_executor)
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    result = target_executor.run(
        f"{sudo}env LD_LIBRARY_PATH={ld} ctest --test-dir {shlex.quote(build_dir)} --output-on-failure",
        timeout=CTEST_TIMEOUT_SECS,
    )
    assert result.ok, f"ctest failed (exit={result.exit_code}):\n{result.stdout[-3000:]}\nstderr: {result.stderr[:500]}"
    assert re.search(
        _PASSED_ROW.format(name="mqd_parse_smoke"), result.stdout
    ), f"host-only mqd_parse_smoke did not pass:\n{result.stdout[-3000:]}"
    smoke = f"{spec.name}_smoke"
    if re.search(_SKIPPED_ROW.format(name=re.escape(smoke)), result.stdout):
        pytest.skip(f"{smoke} reported skip (exit {EXIT_SKIP}) on this node; host fixture passed")
    assert re.search(
        _PASSED_ROW.format(name=re.escape(smoke)), result.stdout
    ), f"{smoke} did not pass:\n{result.stdout[-3000:]}"


def run_binary_step(target_executor, ld_path: dict, binary: str, spec: KfdMesSpec, shape: RunShape) -> None:
    """Run the test binary once and verify exit code, report.json, checks and stdout."""
    sudo = privilege_prefix(target_executor)
    args = f"--gpu-count {shape.gpu_count} "
    if shape.qualify:
        args += "--qualify "
    args += f"--duration-sec {shape.duration_sec} --iterations {shape.iterations}"
    if shape.allow_skip:
        args += " --allow-skip"
    run = run_logged_binary(
        target_executor,
        ld_path,
        binary,
        args,
        sudo=sudo,
        artifacts=ARTIFACTS,
        timeout=shape.timeout,
        allow_skip=shape.allow_skip,
        label=spec.name,
    )
    stdout = run.result.stdout
    report_text = run.artifacts["report.json"]
    assert report_text, "report.json was not produced"
    report = json.loads(report_text)
    assert report.get("result") == "pass", f"report.json result is not pass:\n{report_text[:1500]}"
    checks = {check["name"]: check for check in report.get("checks", [])}
    for name in spec.required_checks:
        assert name in checks, f"required check '{name}' missing from report.json"
        assert checks[name]["pass"] is True, f"check '{name}' failed: {checks[name].get('detail')}"
    assert "[FAIL]" not in stdout, f"report contains a failed row:\n{stdout[-2000:]}"
    assert "OVERALL STATUS: [PASS]" in stdout, f"no overall PASS in output:\n{stdout[-2000:]}"
    cleanup = _QUEUE_CLEANUP_ROW.search(stdout)
    if cleanup is not None:
        assert cleanup.group(1) == "[PASS]", f"queue cleanup check did not pass:\n{stdout[-2000:]}"

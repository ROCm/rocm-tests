# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fixtures for the MIOpen runtime-compilation tests.

PyTorch provisioning is Linux-only, so these Windows tests do not use ``require_torch`` /
``torch_python``. The node's Python with ROCm PyTorch must be set with
``ROCM_TEST_TORCH_PYTHON``; the workload is still launched through ``target_executor``.
``ROCM_TEST_WINDOWS_TOOLCHAIN`` pins the toolchain configuration a job is meant to cover.
"""

from __future__ import annotations

from collections.abc import Callable
import json
import os
import pathlib
import re

import pytest

from framework.common.helpers import windows_shell_command
from framework.reporting.allure_reporter import attach_json, attach_text, step
from tests.e2e.miopen_hiprtc._checks import HiprtcRun
from tests.e2e.miopen_hiprtc._constants import (
    PYTHON_ENV_VAR,
    RESULT_PREFIX,
    RUN_TIMEOUT_SECS,
    TOOLCHAIN_ENV_VAR,
    TOOLCHAIN_LABELS,
)
from tests.e2e.miopen_hiprtc._miopen_log import parse_miopen_log

_SCRIPT = pathlib.Path(__file__).parent / "src" / "miopen_hiprtc_workload.py"
_ATTACHED_LOG_CHARS = 200_000
_UNSAFE_CMD_CHARS = re.compile(r'["&|<>^%]')


def _parse_result(stdout: str) -> dict:
    """Return the workload's result object from its last result line, or an empty dict."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(RESULT_PREFIX):
            try:
                return json.loads(line[len(RESULT_PREFIX) :])
            except json.JSONDecodeError:
                return {}
    return {}


def _require_python() -> str:
    """Return the node Python that has ROCm PyTorch, or fail with a clear reason."""
    python = os.environ.get(PYTHON_ENV_VAR, "").strip()
    if not python:
        pytest.fail(
            f"{PYTHON_ENV_VAR} is unset. Point it at the Windows Python that has ROCm PyTorch, "
            r"for example set ROCM_TEST_TORCH_PYTHON=C:\path\to\python.exe"
        )
    if _UNSAFE_CMD_CHARS.search(python):
        pytest.fail(f"{PYTHON_ENV_VAR} contains characters that are unsafe in a cmd.exe command: {python!r}")
    return python


@pytest.fixture(scope="session")
def expected_toolchain() -> str | None:
    """Toolchain configuration the job is pinned to, or ``None`` when not pinned."""
    value = os.environ.get(TOOLCHAIN_ENV_VAR, "").strip().lower()
    if value and value not in TOOLCHAIN_LABELS:
        pytest.fail(f"{TOOLCHAIN_ENV_VAR}={value!r} is not one of {TOOLCHAIN_LABELS}")
    return value or None


@pytest.fixture
def workload_script(target_executor) -> str:
    """Path of the workload script on the execution node."""
    for executor in target_executor:
        upload_tree = getattr(executor, "upload_tree", None)
        if upload_tree:
            return f"{upload_tree(str(_SCRIPT.parent))}/{_SCRIPT.name}"
    return str(_SCRIPT)


@pytest.fixture
def run_workload(
    target_executor, workload_script: str, expected_toolchain: str | None, record_property
) -> Callable[..., HiprtcRun]:
    """Return ``run(op, dtype="float32", disable_cudnn=False)`` that runs one cold-cache workload."""
    python = _require_python()
    if _UNSAFE_CMD_CHARS.search(workload_script):
        pytest.fail(
            f"workload script path contains characters that are unsafe in a cmd.exe command: {workload_script!r}"
        )

    def _run(op: str, dtype: str = "float32", disable_cudnn: bool = False) -> HiprtcRun:
        args = f"--op {op} --dtype {dtype}" + (" --disable-cudnn" if disable_cudnn else "")
        command = windows_shell_command(f'"{python}" "{workload_script}" {args}', env={"PYTHONUTF8": "1"})
        with step(f"Run {op} ({dtype}) with an empty MIOpen cache"):
            completed = target_executor.run(command, timeout=RUN_TIMEOUT_SECS)
        run = HiprtcRun(
            exit_code=completed.exit_code,
            result=_parse_result(completed.stdout),
            log=parse_miopen_log(f"{completed.stdout}\n{completed.stderr}"),
            stderr=completed.stderr,
        )
        record_property("platform", "windows")
        record_property("gpu_arch", run.gpu_arch)
        record_property("toolchain", run.toolchain)
        attach_json(json.dumps(run.result, indent=2), name="workload result")
        attach_text(completed.stderr[-_ATTACHED_LOG_CHARS:], name="miopen log")
        # Without a result the toolchain is unknown; let the checks report the crash instead.
        if expected_toolchain and run.result and run.toolchain != expected_toolchain:
            pytest.fail(
                f"node toolchain is {run.toolchain!r} but {TOOLCHAIN_ENV_VAR}={expected_toolchain!r}; "
                "this job is not running the configuration it is meant to cover"
            )
        return run

    return _run

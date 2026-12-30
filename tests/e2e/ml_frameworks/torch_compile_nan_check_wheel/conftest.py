# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fixtures for the torch.compile NaN check on the ROCm torch wheels.

``nan_job.py`` runs on the GPU host: it installs the ROCm torch and
``rocm[devel]`` wheels into a CPython 3.12 venv and runs
``torch_compile_nan_test.py`` (amd/ReasonLite-0.6B in bf16,
``torch.compile(fullgraph=True)``, batch 2, sequence 128, 3 iterations).

One result. It passes when the script exits 0 and prints "ALL TESTS PASSED -
No NaN values detected!", and fails otherwise with the script's last "Failure
Reason:" line. A setup failure, a script timeout or an unexpected job failure
is a pytest error whose message starts with ``[<stage>]``.

``ROCM_TEST_*`` overrides listed in ``nan_job.py`` and ``wheel_setup.py`` are
passed to the GPU host.
"""

from __future__ import annotations

import os
import pathlib
import re
import shlex

import pytest

# The NaN script matches pytest's *_test.py pattern but runs only inside the job.
collect_ignore = ["torch_compile_nan_test.py"]

_DIR = pathlib.Path(__file__).resolve().parent
# nan_job.py imports this from the same relative place on the GPU host.
_WHEELS_DIR = _DIR.parents[2] / "common" / "rocm_wheels"
_DEFAULT_TIMEOUT_MIN = "60"
_DEFAULT_CHECK_TIMEOUT_S = "1800"
# Only bounds a stuck job; the job applies the real limits.
_NO_CAP_S = 7 * 86400.0
_GUARD_S = 3600.0
_FORWARDED_ENV = (
    "ROCM_TEST_ROCM_VERSION",
    "ROCM_TEST_GPU_ARCH",
    "ROCM_TEST_TORCH_SERIES",
    "ROCM_TEST_TORCH_INDEX_URL",
    "ROCM_TEST_ROCM_INDEX_URL",
    "ROCM_TEST_NAN_MODEL",
    "ROCM_TEST_NAN_BATCH_SIZE",
    "ROCM_TEST_NAN_SEQ_LENGTH",
    "ROCM_TEST_NAN_ITERATIONS",
    "ROCM_TEST_NAN_NO_COMPILE",
    "ROCM_TEST_NAN_CHECK_TIMEOUT",
    "ROCM_TEST_NAN_TIMEOUT_MIN",
    "PYTHON312_TARBALL_URL",
)
_TEST_SCRIPT = "torch_compile_nan_test.py"
_PASS_SIGNAL = "ALL TESTS PASSED - No NaN values detected!"
_FAILURE_REASON = "Failure Reason:"
_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def _tail(text: str, lines: int = 25) -> str:
    return "\n".join((text or "").strip().splitlines()[-lines:])


def _outer_timeout() -> float:
    try:
        setup_min = float(os.environ.get("ROCM_TEST_NAN_TIMEOUT_MIN", _DEFAULT_TIMEOUT_MIN))
        check_s = float(os.environ.get("ROCM_TEST_NAN_CHECK_TIMEOUT", _DEFAULT_CHECK_TIMEOUT_S))
    except ValueError:
        return _NO_CAP_S  # the job reports a bad value as a setup error
    if setup_min <= 0:
        return _NO_CAP_S
    return setup_min * 60 + max(check_s, 0) + _GUARD_S


@pytest.fixture
def torch_nan_failure(target_executor, rock_dir: str) -> str | None:
    """Run the wheel job; None on pass, the failure message on fail, a pytest error otherwise."""
    executor = next(iter(target_executor))
    job_dir = str(_DIR)
    if hasattr(executor, "upload_tree"):
        executor.upload_tree(str(_WHEELS_DIR))
        job_dir = str(executor.upload_tree(str(_DIR)))
    exports = [f"{name}={shlex.quote(os.environ[name])}" for name in _FORWARDED_ENV if name in os.environ]
    command = " ".join(["env", *exports, "python3", shlex.quote(f"{job_dir}/nan_job.py"), shlex.quote(rock_dir)])
    try:
        result = target_executor.run(command, timeout=_outer_timeout())
    except TimeoutError as error:
        pytest.fail(f"[unexpected exception] the wheel job did not finish: {error}", pytrace=False)
    text = _ANSI.sub("", f"{result.stdout or ''}\n{result.stderr or ''}").replace("\r", "\n")
    selected = re.search(r"^selected wheel: (.*)$", text, re.MULTILINE)
    context = selected.group(1) if selected else ""

    setup = re.search(r"^NAN_SETUP_ERROR=(\S+)\n(?:\1: )?(.*)", text, re.MULTILINE | re.DOTALL)
    if setup:
        pytest.fail(f"[{setup.group(1)}] {_tail(setup.group(2), 40)}", pytrace=False)
    begin, end = text.find("NAN_RUN_BEGIN"), text.find("NAN_RUN_END")
    output = text[begin + len("NAN_RUN_BEGIN") : end] if 0 <= begin < end else ""
    if re.search(r"^NAN_RUN_TIMEOUT=", text, re.MULTILINE):
        limit = re.search(r"^script timeout: (\S+) \(source=(.*)\)$", text, re.MULTILINE)
        seconds, source = limit.groups() if limit else ("disabled", "")
        cap = f"{seconds} ({source})" if seconds != "disabled" else f"the remaining setup budget ({source})"
        pytest.fail(
            f"[timeout] {_TEST_SCRIPT} timed out after {cap} before reporting a verdict; "
            f"raise ROCM_TEST_NAN_CHECK_TIMEOUT ({context}):\n{_tail(output)}",
            pytrace=False,
        )
    job_error = re.search(r"^NAN_JOB_ERROR\n(.*)$", text, re.MULTILINE)
    if job_error:
        pytest.fail(f"[unexpected exception] {job_error.group(1)}", pytrace=False)
    exit_match = re.search(r"^NAN_RUN_EXIT=(-?\d+)", text, re.MULTILINE)
    if not exit_match:
        pytest.fail(f"[unexpected exception] wheel job failed (exit={result.exit_code}):\n{_tail(text)}", pytrace=False)

    exit_code = int(exit_match.group(1))
    if exit_code == 0 and _PASS_SIGNAL in output:
        return None
    reasons = [line.strip() for line in output.splitlines() if _FAILURE_REASON in line]
    message = (
        reasons[-1]
        if reasons
        else f"Test failed, expected output not found. Expected string from test output: '{_PASS_SIGNAL}'"
    )
    return f"{message} (exit_code={exit_code}, {context})\n{_tail(output)}"

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PyTorch AOTriton attention suite against the provisioned ROCm torch wheel.

Runs ROCm/pytorch's ``test/test_transformers.py`` (scaled dot product attention through AOTriton, plus
the other transformer tests in the file) as one pytest process with every GPU on the node visible. The
checkout matches the wheel's ``torch.version.git_version``, so the tests agree with the installed
``torch.testing._internal``. Any failure in the file fails this case, not only the AOTriton subset.
Experimental AOTriton stays off. The JUnit report must agree with pytest's summary line; it is kept
next to the test log and names every failing case.

PyTorch comes from the shared provisioner (``--pre-install pytorch=...``, or a lazy install). Set
``ROCM_TEST_TORCH_SERIES`` to a torch line such as ``2.14`` to make a torch from another line a setup
error.
"""

from __future__ import annotations

import logging
import shlex

import pytest

from framework.common.helpers import executor_log_file
from tests.e2e.ml_frameworks.aotriton._constants import (
    GPU_COUNT_ARG,
    PYTEST_KILL_GRACE_SECS,
    PYTEST_TIMEOUT_SECS,
    RUN_TIMEOUT,
    SUITE_FILE,
    TIMEOUT_EXIT_CODES,
    suite_env,
)
from tests.e2e.ml_frameworks.aotriton._result_parser import parse_junit_xml, parse_summary, reconcile

logger = logging.getLogger(__name__)

# Sentinels bracketing the JUnit XML report catted onto stdout after the run.
_JUNIT_START = "__AOTRITON_JUNIT_START__"
_JUNIT_END = "__AOTRITON_JUNIT_END__"


def _suite_command(root: str, torch_python: str, ld_library_path: str) -> str:
    """Return the sh script that runs the suite, then prints its JUnit report between the sentinels."""
    pytest_cmd = (
        f"{suite_env(ld_library_path)} timeout -k {PYTEST_KILL_GRACE_SECS} {PYTEST_TIMEOUT_SECS} "
        f"{shlex.quote(torch_python)} -m pytest {SUITE_FILE} -v --color=no -p no:cacheprovider "
        '--junitxml="$report/junit.xml"'
    )
    return "\n".join(
        (
            f"cd {shlex.quote(root)} || exit 1",
            "report=$(mktemp -d) || exit 1",
            pytest_cmd,
            "rc=$?",
            f"echo {_JUNIT_START}",
            'cat "$report/junit.xml" 2>/dev/null',
            f"echo {_JUNIT_END}",
            'rm -rf "$report"',
            "exit $rc",
        )
    )


def _split_junit(stdout: str) -> tuple[str, str]:
    """Split *stdout* into pytest's output and the JUnit report printed after it (``""`` if absent)."""
    start = stdout.rfind(_JUNIT_START)
    end = stdout.rfind(_JUNIT_END)
    if start == -1 or end < start:
        return stdout, ""
    return stdout[:start], stdout[start + len(_JUNIT_START) : end].strip()


def _keep_junit(xml_text: str, framework_config, request) -> str:
    """Write the JUnit report next to the test's executor log; return its path, or ``""`` without one."""
    if not xml_text:
        return ""
    log = executor_log_file(framework_config.framework.artifact_dir, request.node.name, request.node.nodeid)
    path = log.with_name(f"{log.stem}.junit.xml")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(xml_text + "\n", encoding="utf-8")
    return str(path)


def _names(names: list[str]) -> list[str]:
    """Return *names* without repeats, capped for an assertion message."""
    return list(dict.fromkeys(names))[:50]


@pytest.mark.gpu_count(GPU_COUNT_ARG)
@pytest.mark.gpu_vram(8)
@pytest.mark.runtime.medium
def test_pyt_aotriton_wheel(
    target_executor, torch_python: str, ld_path: dict, pytorch_ci_checkout: str, request, framework_config
):
    """Run test/test_transformers.py and require a clean run whose JUnit report matches the summary.

    A timeout, a missing or unparseable JUnit report, a missing summary line, a run with no tests, or a
    report that does not match the summary is a result error. Exit 1 with failed or errored cases is a
    product failure, and the assertion lists the cases.
    """
    command = _suite_command(pytorch_ci_checkout, torch_python, ld_path["LD_LIBRARY_PATH"])
    result = target_executor.run(command, timeout=RUN_TIMEOUT)

    output, xml_text = _split_junit(result.stdout)
    junit_path = _keep_junit(xml_text, framework_config, request)
    summary = parse_summary(output)
    junit = parse_junit_xml(xml_text)
    logger.info(
        "test_transformers.py: exit=%s summary=%s junit=%s kept at %s", result.exit_code, summary, junit, junit_path
    )
    tail = f"stdout tail: {output[-3000:]}\nstderr tail: {result.stderr[-2000:]}"

    timed_out = result.exit_code in TIMEOUT_EXIT_CODES
    assert not timed_out, f"{SUITE_FILE} hit the {PYTEST_TIMEOUT_SECS}s pytest cap (exit={result.exit_code}):\n{tail}"
    assert junit is not None, f"{SUITE_FILE} wrote no parseable JUnit report (exit={result.exit_code}):\n{tail}"
    assert summary is not None, f"{SUITE_FILE} printed no pytest summary line (exit={result.exit_code}):\n{tail}"
    assert summary.ran > 0, f"{SUITE_FILE} ran no tests (exit={result.exit_code}, {summary}):\n{tail}"
    mismatch = reconcile(summary, junit)
    assert not mismatch, f"JUnit report {junit_path} does not match the pytest summary: {mismatch}\n{tail}"

    clean = summary.failed == 0 and summary.errors == 0
    expected_exit = 0 if clean else 1
    assert result.exit_code == expected_exit, f"pytest exit {result.exit_code} does not match {summary}:\n{tail}"
    assert clean, (
        f"{SUITE_FILE}: {summary.failed} failed, {summary.errors} errors, {summary.passed} passed "
        f"(JUnit report: {junit_path}):\n"
        f"failed: {_names(junit.failed_names)}\nerrored: {_names(junit.errored_names)}"
    )

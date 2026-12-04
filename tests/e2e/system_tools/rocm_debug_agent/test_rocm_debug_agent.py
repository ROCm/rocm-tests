# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""ROCm debug-agent self-test.

Runs the ``run-test.py`` shipped with the ROCm install against the installed test binary. The suite must pass and
must not report a core dump.

``hw.gpu``, ``ci.nightly``, ``e2e.stack`` and ``os.linux`` come from the ``tests/e2e/system_tools`` profile;
``layer.driver`` overrides its ``layer.runtime``.
"""

from __future__ import annotations

import re
import shlex

import pytest

# test_help allows 10 s. On some boards the first -h run is still inside runtime startup when the runner kills it,
# so that one limit is raised; the usage-banner check is unchanged.
_HELP_TIMEOUT_FROM = "'timeout': 10,"
_HELP_TIMEOUT_TO = "'timeout': 120,"
_PASS_MARKERS = ("OVERALL: PASS", "rocm-debug-agent test Pass!")
_LOG_RE = re.compile(r"^Diagnostic log: (\S+)$", re.MULTILINE)
_RUN_TIMEOUT = 900.0


def _help_excerpt(text: str) -> str:
    """Return the test_help section of a run-test.py log."""
    lines = []
    show = False
    for line in text.splitlines():
        if "test_help:" in line:
            show = True
        if not show:
            continue
        lines.append(line)
        if "test_log_level:" in line and "test_help:" not in line:
            break
    return "\n".join(lines)


@pytest.mark.layer.driver
@pytest.mark.runtime.fast
def test_rocm_debug_agent(target_executor, ld_path: dict, debug_agent_runner) -> None:
    """The packaged debug-agent runner must pass and must not core-dump.

    Configuration: copy only ``run-test.py`` to a scratch directory on the node, raise the help-test timeout from
    10 s to 120 s, and run it against the installed test directory, so the test binary's ``$ORIGIN``-relative
    RUNPATH still resolves into the ROCm install. ``TMPDIR`` is the scratch directory, which receives the saved code
    objects and, when the install is read-only, the runner's log.
    Verification: the runner exits 0, its output does not contain ``core dumped``, and it reports ``OVERALL: PASS``
    (``rocm-debug-agent test Pass!`` on older runners).

    Args:
        target_executor: Runs the copy, the runner and the cleanup on the GPU node.
        ld_path: ``LD_LIBRARY_PATH`` for the ROCm install.
        debug_agent_runner: Packaged runner and test directory.
    """
    mktemp = target_executor.run("mktemp -d -t rocm-debug-agent-XXXXXX")
    lines = [line.strip() for line in (mktemp.stdout or "").splitlines() if line.strip()]
    assert mktemp.ok, f"mktemp failed (exit={mktemp.exit_code}): {mktemp.stderr}"
    assert lines, f"mktemp printed no directory:\n{mktemp.stdout}"
    work_dir = lines[-1]
    quoted_work = shlex.quote(work_dir)
    script = shlex.quote(f"{work_dir}/run-test.py")
    patch = shlex.quote(f"s/{_HELP_TIMEOUT_FROM}/{_HELP_TIMEOUT_TO}/")

    try:
        setup = target_executor.run(
            f"cp {shlex.quote(debug_agent_runner.script)} {quoted_work}/ && sed -i {patch} {script}"
        )
        assert setup.ok, f"staging run-test.py in {work_dir} failed:\n{setup.stderr}"

        result = target_executor.run(
            f"ulimit -c 0 && env TMPDIR={quoted_work} LD_LIBRARY_PATH={shlex.quote(ld_path['LD_LIBRARY_PATH'])} "
            f"python3 {script} {shlex.quote(debug_agent_runner.test_dir)}",
            timeout=_RUN_TIMEOUT,
        )
        text = (result.stdout or "") + (result.stderr or "")
        if not result.ok:
            log_match = _LOG_RE.search(result.stdout or "")
            if log_match:
                log = target_executor.run(f"tail -c 20000 {shlex.quote(log_match.group(1))} 2>/dev/null || true")
                excerpt = _help_excerpt(log.stdout or "")
                if excerpt:
                    text += f"\n--- run-test.log test_help ---\n{excerpt}"
    finally:
        target_executor.run(f"rm -rf {quoted_work}")

    assert result.ok, f"rocm-debug-agent runner failed (exit={result.exit_code}):\n{text[-4000:]}"
    assert "core dumped" not in text, f"rocm-debug-agent dumped core:\n{text[-4000:]}"
    assert any(
        marker in text for marker in _PASS_MARKERS
    ), f"runner exited 0 without a pass marker ({' or '.join(_PASS_MARKERS)}):\n{text[-4000:]}"

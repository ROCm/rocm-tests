# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_hwq_heuristic.py -- HIP CLR hardware-queue selection heuristic validation.

Unit-level validation of the CLR queue selection logic under four controlled
scenarios that exercise balanced load, imbalanced load, sticky queue assignment,
and null stream isolation.

Runs the same five commands as the legacy QA cell (rocr-hwq-heuristic-test):
each scenario on its own under ``DEBUG_HIP_DYNAMIC_QUEUES=1`` (the CLR default),
then all four in one process under ``DEBUG_HIP_DYNAMIC_QUEUES=2``, the only mode
that adds a dedicated null-stream hardware queue.

Binary compiled via CMake from:
    tests/e2e/hwq_heuristic/src/hwq_heuristic_test.cpp

Binary output location:
    output/test-binaries/hwq_heuristic/build/hwq_heuristic_test

``runtime.fast`` is declared explicitly on the test function.

Scenario reference:
    A — balanced load: 4 streams, short kernels → round-robin queue assignment
    B — imbalanced load: stream 0 gets many short kernels, streams 1-3 get long
        kernels → streams 1-3 land on less-busy queues
    C — sticky queue: single stream, submit+sync+submit → timing ratio < 2.0
        (same queue reused).  Warns instead of failing on timing-sensitive hosts.
    D — null stream isolation: null stream + 8 explicit streams concurrent →
        null stream retains its queue; no HIP errors

Pass criteria (from the binary itself):
    Each scenario prints ``PASS scenario X`` on success; ``--scenario=all``
    prints one such line per scenario.
    Scenario C prints ``WARN`` if timing ratio > 2.0 but does not fail.

Prerequisites:
    - ``--rock-dir`` or ``ROCK_DIR`` env var pointing to a ROCm/TheRock install.
    - At least one AMD GPU visible to the test runner.
    - ``cmake`` on PATH (for the build fixture).
"""

import warnings

import pytest

_ALL_SCENARIOS = ("A", "B", "C", "D")


@pytest.mark.runtime.fast
@pytest.mark.parametrize(
    ("dq_mode", "scenario"),
    [(1, s) for s in _ALL_SCENARIOS] + [(2, "all")],
    ids=[f"mode1-{s}" for s in _ALL_SCENARIOS] + ["mode2-all"],
)
def test_hwq_heuristic(
    target_executor,
    ld_path: dict,
    hwq_heuristic_binary: str,
    dq_mode: int,
    scenario: str,
):
    """Validate HIP queue-selection heuristic for the given queue mode and scenario."""
    ld = ld_path["LD_LIBRARY_PATH"]
    result = target_executor.run(
        f"env LD_LIBRARY_PATH={ld} DEBUG_HIP_DYNAMIC_QUEUES={dq_mode} " f"{hwq_heuristic_binary} --scenario={scenario}"
    )
    label = f"hwq_heuristic mode {dq_mode} scenario {scenario}"
    assert result.ok, (
        f"{label} failed (exit={result.exit_code}):\n" f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    # Belt-and-suspenders: binary writes "FAIL scenario X" to stderr when a
    # scenario function returns non-zero.  Scenario C is the only exception —
    # it may write "WARN: ..." to stderr but never "FAIL".
    assert "FAIL" not in result.stderr, (
        f"{label}: unexpected FAIL in stderr (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    expected = _ALL_SCENARIOS if scenario == "all" else (scenario,)
    for each in expected:
        assert f"PASS scenario {each}" in result.stdout, (
            f"{label}: expected 'PASS scenario {each}' in stdout "
            f"(scenario may not have run or printed unexpected output):\n"
            f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
        )
    # Scenario C is timing-sensitive: the binary prints WARN to stderr when the
    # phase1/phase0 ratio exceeds 2.0 (possible queue reassignment) but still
    # exits 0.  Surface this as a Python warning so it appears in the test run
    # output without causing a failure.
    if "C" in expected and result.stderr and "WARN" in result.stderr:
        warnings.warn(f"{label} timing warning: {result.stderr.strip()}", stacklevel=2)

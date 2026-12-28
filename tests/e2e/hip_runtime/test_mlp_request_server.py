# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_mlp_request_server.py -- HIP stream capture and graph replay regression test.

Runs ``mlp_request_server`` once per stage (``--stage training|serving``):

- ``training``: a capture invalidated by ``hipEventQuery`` must reject later records.
- ``serving``: worker streams destroyed after recording join events must keep the join.

Exit code 2 (``BLOCKED``: setup or a scenario precondition failed) maps to ``pytest.skip``. A failure whose
only reason is the stage's known runtime anomaly (ROCM-37453) maps to ``pytest.xfail``; any other failure stays red.

``runtime.fast`` is declared explicitly; the rest comes from the ``hip_runtime`` profile.
"""

import pytest

_BLOCKED_EXIT_CODE = 2
_REASON_PREFIX = "Reason: "
_DEFECT_ID = "ROCM-37453"

_KNOWN_ANOMALIES = {
    "training": "hipEventRecord(stepStop) returned hipSuccess after the capture was invalidated",
    "serving": "hipStreamEndCapture returned hipErrorStreamCaptureUnjoined",
}


def _failure_reasons(stdout: str) -> list[str]:
    lines = (line.strip() for line in stdout.splitlines())
    return [line.removeprefix(_REASON_PREFIX) for line in lines if line.startswith(_REASON_PREFIX)]


@pytest.mark.runtime.fast
@pytest.mark.parametrize("stage", ["training", "serving"])
def test_mlp_request_server_stream_capture(target_executor, binary_cmd, mlp_request_server_binary: str, stage: str):
    """Validate one HIP stream-capture scenario of the MLP request server."""
    result = target_executor.run(binary_cmd(mlp_request_server_binary, f"--stage {stage}"))
    if result.exit_code == _BLOCKED_EXIT_CODE:
        pytest.skip(f"{stage} blocked:\n{result.stdout[-2000:]}\n{result.stderr[-500:]}")

    reasons = _failure_reasons(result.stdout)
    if result.exit_code == 1 and len(reasons) == 1 and _KNOWN_ANOMALIES[stage] in reasons[0]:
        pytest.xfail(f"{_DEFECT_ID}: {reasons[0]}")

    assert result.ok, f"{stage} failed (exit={result.exit_code}):\n{result.stdout[-2000:]}\n{result.stderr[-500:]}"
    assert "RESULT: PASS" in result.stdout, f"{stage}: expected 'RESULT: PASS':\n{result.stdout[-2000:]}"

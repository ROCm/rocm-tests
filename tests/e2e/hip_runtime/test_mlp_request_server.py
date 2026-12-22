# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_mlp_request_server.py -- HIP stream capture and graph replay regression test.

Runs ``mlp_request_server`` once per stage (``--stage training|serving``):

- ``training``: a capture invalidated by ``hipEventQuery`` must reject later records.
- ``serving``: worker streams destroyed after recording join events must keep the join.

``runtime.fast`` is declared explicitly; the rest comes from the ``hip_runtime`` profile.
"""

import pytest


@pytest.mark.runtime.fast
@pytest.mark.parametrize("stage", ["training", "serving"])
def test_mlp_request_server_stream_capture(target_executor, binary_cmd, mlp_request_server_binary: str, stage: str):
    """Validate one HIP stream-capture scenario of the MLP request server."""
    result = target_executor.run(binary_cmd(mlp_request_server_binary, f"--stage {stage}"))
    assert result.ok, f"{stage} failed (exit={result.exit_code}):\n{result.stdout[-2000:]}\n{result.stderr[-500:]}"
    assert "RESULT: PASS" in result.stdout, f"{stage}: expected 'RESULT: PASS':\n{result.stdout[-2000:]}"

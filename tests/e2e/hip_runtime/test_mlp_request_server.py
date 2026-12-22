# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_mlp_request_server.py -- HIP stream capture and graph replay regression test.

Compiles ``mlp_request_server`` from ``tests/e2e/hip_runtime/src/mlp_request_server.cpp``
and runs each scenario as its own parametrized case via ``--stage`` so a failure
isolates to one stream-capture path:

- ``training``: a same-thread ``hipEventQuery`` against a non-capturing stream
  invalidates the Global training capture; subsequent ``hipEventRecord`` must be
  rejected with ``hipErrorStreamCaptureInvalidated`` and must not execute live on GPU.
  The eager training fallback must then converge and match a CPU reference.
- ``serving``: destroying worker streams after recording their join events but before
  the coordinator joins must not lose the join dependency
  (``hipErrorStreamCaptureUnjoined``), verified against a pinned-pool control and an
  eager CPU-checked batch.

Binary exit codes: ``0`` = PASS, ``1`` = FAIL, ``2`` = BLOCKED.

``runtime.fast`` is declared explicitly; ``hw.gpu``, ``layer.runtime``, ``ci.nightly``,
and ``os.linux`` are auto-injected by the ``tests/e2e/hip_runtime/`` category profile.
"""

import pytest

_STAGES = ["training", "serving"]
_BLOCKED_EXIT = 2


@pytest.mark.runtime.fast
@pytest.mark.parametrize("stage", _STAGES)
def test_mlp_request_server(
    target_executor,
    binary_cmd,
    mlp_request_server_binary: str,
    stage: str,
):
    """Validate one HIP stream-capture scenario of the MLP request server."""
    result = target_executor.run(binary_cmd(mlp_request_server_binary, f"--stage {stage}"))
    output = f"stdout:\n{result.stdout[-2000:]}\nstderr:\n{result.stderr[-500:]}"
    assert result.exit_code != _BLOCKED_EXIT, f"{stage}: precondition blocked (exit={result.exit_code}):\n{output}"
    assert "RESULT: BLOCKED" not in result.stdout, f"{stage}: precondition blocked:\n{output}"
    assert result.ok, f"{stage}: mlp_request_server failed (exit={result.exit_code}):\n{output}"
    assert "RESULT: PASS" in result.stdout, f"{stage}: expected 'RESULT: PASS':\n{output}"
    assert "[RuntimeAnomaly]" not in result.stdout, f"{stage}: runtime anomaly detected:\n{output}"

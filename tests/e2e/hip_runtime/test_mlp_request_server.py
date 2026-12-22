# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_mlp_request_server.py -- HIP stream capture and graph replay regression test.

Compiles ``mlp_request_server`` from ``tests/e2e/hip_runtime/src/mlp_request_server.cpp``
and exercises two HIP stream-capture invariants alongside eager CPU-verified fallbacks:

1. Invalidated Global capture: a same-thread ``hipEventQuery`` against a non-capturing
   stream invalidates the training capture; subsequent ``hipEventRecord`` must be
   rejected with ``hipErrorStreamCaptureInvalidated`` and must not execute live on GPU.
2. Short-lived worker streams during fork/join capture: destroying worker streams after
   recording their join events but before the coordinator joins must not lose the join
   dependency (``hipErrorStreamCaptureUnjoined``), verified against a pinned-pool control.

Binary exit codes: ``0`` = PASS, ``1`` = FAIL, ``2`` = BLOCKED.

``runtime.fast`` is declared explicitly; ``hw.gpu``, ``layer.runtime``, ``ci.nightly``,
and ``os.linux`` are auto-injected by the ``tests/e2e/hip_runtime/`` category profile.
"""

import pytest


@pytest.mark.runtime.fast
def test_mlp_request_server(
    target_executor,
    binary_cmd,
    mlp_request_server_binary: str,
):
    """Validate HIP stream capture invalidation and fork/join worker stream lifetimes."""
    result = target_executor.run(binary_cmd(mlp_request_server_binary))
    assert result.exit_code != 2, (
        f"mlp_request_server precondition blocked (exit={result.exit_code}):\n"
        f"stdout:\n{result.stdout[-2000:]}\nstderr:\n{result.stderr[-500:]}"
    )
    assert "RESULT: BLOCKED" not in result.stdout, (
        f"mlp_request_server precondition blocked:\n"
        f"stdout:\n{result.stdout[-2000:]}\nstderr:\n{result.stderr[-500:]}"
    )
    assert result.ok, (
        f"mlp_request_server failed (exit={result.exit_code}):\n"
        f"stdout:\n{result.stdout[-2000:]}\nstderr:\n{result.stderr[-500:]}"
    )
    assert "RESULT: PASS" in result.stdout, f"Expected 'RESULT: PASS' in stdout:\n{result.stdout[-2000:]}"
    assert "RESULT: FAIL" not in result.stdout, f"'RESULT: FAIL' found in stdout:\n{result.stdout[-2000:]}"
    assert "[RuntimeAnomaly]" not in result.stdout, f"Runtime anomaly detected in stdout:\n{result.stdout[-2000:]}"

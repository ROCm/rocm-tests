# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_capture_event_wait_probe.py -- HIP stream capture event wait isolation probe.

Validates that ``hipStreamWaitEvent`` on an event recorded outside an active
stream capture:

* Succeeds and inserts a ``hipGraphNodeTypeWaitEvent`` node when
  ``hipEventWaitExternal`` is passed (control case).
* Returns ``hipErrorStreamCaptureIsolation``, invalidates the capturing stream,
  and causes ``hipStreamEndCapture`` to return
  ``hipErrorStreamCaptureInvalidated`` with a null graph when ``flags = 0``.

Binary compiled via ``compile_binary`` from:
    tests/e2e/hip_runtime/src/capture_event_wait_probe.cpp
"""

import pytest


@pytest.mark.runtime.fast
@pytest.mark.xfail(
    strict=False,
    reason="ROCM-37341: hipStreamWaitEvent(flags=0) on external event returns hipSuccess with waitEventNodes=0",
)
def test_capture_event_wait_probe(
    target_executor,
    binary_cmd,
    capture_event_wait_probe_binary: str,
):
    """Validate HIP stream capture isolation on external event wait."""
    result = target_executor.run(binary_cmd(capture_event_wait_probe_binary))
    if result.exit_code == 2 or "RESULT: BLOCKED" in result.stdout:
        pytest.skip(
            f"capture_event_wait_probe blocked (exit={result.exit_code}):\n"
            f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
        )
    assert result.ok, (
        f"capture_event_wait_probe failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert "RESULT: PASS" in result.stdout, f"Expected 'RESULT: PASS' in stdout:\n{result.stdout[:2000]}"
    assert "RESULT: FAIL" not in result.stdout, f"Failure reported in stdout:\n{result.stdout[:2000]}"

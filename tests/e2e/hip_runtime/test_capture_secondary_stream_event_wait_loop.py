# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_capture_secondary_stream_event_wait_loop.py -- HIP stream capture fork/join loop.

Ported from:   capture_secondary_stream_event_wait_loop/ (workspace standalone)
Upstream ref:  workspace local standalone sources
Ported on:     2026-12-24
OSS license:   MIT

Validates that stream capture fork/join via a secondary-stream
``hipStreamWaitEvent`` produces a correct instantiated graph:

1. Origin begins capture, records a fork event; secondary waits and runs the
   transform kernel (joining the capture); origin runs the side kernel; join
   event; combine on origin.
2. Graph shape has the expected kernel nodes and fork/join dependencies
   (transform/side after produce; combine after transform/side).
3. Instantiated graph replays many times and matches the host reference;
   all pipeline buffers are cleared before each replay.
4. Hang watchdog on capture/instantiate and each replay; exit 2 / ``RESULT:
   BLOCKED`` (no device) maps to skip.

CLI: ``[captures] [launches_per_capture]`` (binary defaults 10 and 100).
Nightly/smoke uses ``3 10``; set ``ROCM_TEST_WORKLOAD_SCALE=full`` for ``10 100``.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/hip_runtime/:
    hw.gpu, layer.runtime, ci.nightly, e2e.stack, os.linux

Explicit markers:
    runtime.fast
"""

import pytest

_BLOCKED_EXIT_CODE = 2
_SMOKE_ARGS = "3 10"
_FULL_ARGS = "10 100"
_RUN_TIMEOUT_SECS = 120.0


@pytest.mark.runtime.fast
def test_capture_secondary_stream_event_wait_loop(
    target_executor,
    binary_cmd,
    capture_secondary_stream_event_wait_loop_binary: str,
    workload_scale: str,
):
    """Replay fork/join captured graphs and verify host-reference output."""
    args = _FULL_ARGS if workload_scale == "full" else _SMOKE_ARGS
    result = target_executor.run(
        binary_cmd(capture_secondary_stream_event_wait_loop_binary, args),
        timeout=_RUN_TIMEOUT_SECS,
    )
    if result.exit_code == _BLOCKED_EXIT_CODE or "RESULT: BLOCKED" in result.stdout:
        pytest.skip(
            f"capture_secondary_stream_event_wait_loop blocked "
            f"(exit={result.exit_code}):\n"
            f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
        )
    assert result.ok, (
        f"capture_secondary_stream_event_wait_loop failed "
        f"(exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert "RESULT: PASS" in result.stdout, f"Expected 'RESULT: PASS' in stdout:\n{result.stdout[:2000]}"
    assert "RESULT: FAIL" not in result.stdout, f"Failure reported in stdout:\n{result.stdout[:2000]}"

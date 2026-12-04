# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_hwq_rocprof_queue_trace.py -- HIP dynamic queue spread observed in a rocprof kernel trace.

Profiles ``hwq_multistream_throughput_bench`` with ``DEBUG_HIP_DYNAMIC_QUEUES=2`` under rocprofv3
(``--kernel-trace``, CSV output), or rocprof when rocprofv3 is absent. The bench launches ``fma_kernel``
on 8 streams x 16 kernels per stream. ``analyze_traces.py`` counts the dispatches and the distinct queue
ids in the trace, so a pass needs evidence that the streams were spread over several queues, not only a
clean exit from the bench.

Binary compiled via CMake from:
    tests/e2e/hwq_heuristic/src/hwq_multistream_throughput_bench.cpp

Helper scripts, staged on the execution node:
    tests/e2e/hwq_heuristic/src/rocprof_queue_trace/run_profiler.py
    tests/e2e/hwq_heuristic/src/rocprof_queue_trace/analyze_traces.py

Pass criteria:
    - rocprofv3 or rocprof is on the node; a missing profiler fails, it never skips.
    - The profiler wrote a CSV or JSON trace.
    - The bench reports ``DEBUG_HIP_DYNAMIC_QUEUES=2`` in its environment header.
    - ``fma_kernel`` occurs at least 8 x 16 times in the trace.
    - The trace names more than one queue id.
    - The wrapper exits 0.

Runs on gfx950 (MI350X) only; other architectures skip.
"""

from __future__ import annotations

import re
import shlex

import pytest

_TIMEOUT_SECS = 1800.0
# STREAMS x KERNELS in run_profiler.py.
_MIN_KERNELS = 8 * 16
_ENV_MODE_RE = re.compile(r"hip_runtime_version=\d+ DEBUG_HIP_DYNAMIC_QUEUES=2\b")
_KERNEL_COUNT_RE = re.compile(r"fma_kernel_count:\s*(\d+)")
_QUEUE_COUNT_RE = re.compile(r"queue_id_count:\s*(\d+)")


def _reported_count(pattern: re.Pattern[str], text: str) -> int:
    """Return the count the analyzer printed for *pattern*, or -1 when it printed none."""
    match = pattern.search(text)
    return int(match.group(1)) if match else -1


@pytest.mark.runtime.fast
def test_hwq_rocprof_queue_trace(
    target_executor,
    rock_dir: str,
    ld_path: dict,
    hwq_multistream_throughput_binary: str,
    hwq_rocprof_scripts_dir: str,
):
    """Trace the multistream bench under rocprof and require fma_kernel dispatches on more than one queue."""
    script = f"{hwq_rocprof_scripts_dir.rstrip('/')}/run_profiler.py"
    inner = (
        "set -euo pipefail; "
        "out=$(mktemp -d /tmp/hwq_rocprof_queue_trace.XXXXXX); "
        "trap 'rm -rf \"$out\"' EXIT; "
        f"env PATH={shlex.quote(rock_dir + '/bin')}:${{PATH}} "
        f"LD_LIBRARY_PATH={shlex.quote(ld_path['LD_LIBRARY_PATH'])} "
        "DEBUG_HIP_DYNAMIC_QUEUES=2 "
        f'python3 {shlex.quote(script)} {shlex.quote(hwq_multistream_throughput_binary)} "$out"'
    )
    result = target_executor.run(f"bash -lc {shlex.quote(inner)}", timeout=_TIMEOUT_SECS)
    text = f"{result.stdout or ''}\n{result.stderr or ''}"
    tail = text[-4000:]

    assert (
        "No rocprofv3/rocprof in PATH" not in text
    ), f"rocprofv3 and rocprof were missing; the queue trace did not run:\n{tail}"
    assert "No analyzable trace files found." not in text, f"profiler did not write a .csv or .json trace:\n{tail}"
    assert _ENV_MODE_RE.search(text), f"bench log did not show DEBUG_HIP_DYNAMIC_QUEUES=2:\n{tail}"
    kernel_count = _reported_count(_KERNEL_COUNT_RE, text)
    assert kernel_count >= _MIN_KERNELS, f"fma_kernel count {kernel_count} is below {_MIN_KERNELS}:\n{tail}"
    queue_count = _reported_count(_QUEUE_COUNT_RE, text)
    assert queue_count > 1, f"queue id count {queue_count} is not more than one:\n{tail}"
    assert result.ok, f"hwq rocprof queue trace failed (exit={result.exit_code}):\n{tail}"

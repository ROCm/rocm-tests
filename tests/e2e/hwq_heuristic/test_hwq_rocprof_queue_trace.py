# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""HWQ rocprof queue trace.

``hwq_multistream_throughput_bench`` is built for the first GPU's gfx arch, then
``rocprof_queue_trace/run_profiler_test.sh`` runs from a scratch copy of its
directory with ``DEBUG_HIP_DYNAMIC_QUEUES=2`` as root (``sudo -n`` when not root).
The wrapper profiles the bench with rocprofv3 (pftrace) or rocprof, or runs it
without a profiler when neither is on PATH, and prints a best-effort trace
summary. Pass requires ``PASS`` in the output.

Directory profile ``tests/e2e/hwq_heuristic`` injects ``hw.gpu``,
``layer.runtime``, ``ci.nightly``, ``e2e.stack``, and ``os.linux``.
``runtime.*`` is declared on the test.
"""

from __future__ import annotations

import shlex

import pytest

# No run limit in practice.
_TIMEOUT = 86400.0


@pytest.mark.runtime.medium
def test_hwq_rocprof_queue_trace(
    target_executor,
    rock_dir: str,
    ld_path: dict,
    hwq_multistream_bench_binary,
    hwq_rocprof_wrapper_dir: str,
):
    """Profile the multistream HWQ bench and require ``PASS`` in the output."""
    binary = hwq_multistream_bench_binary()
    ld = ld_path["LD_LIBRARY_PATH"]
    # Root, like the original; -E keeps the GPU selection the framework set.
    inner = (
        'as_root() { if [ "$(id -u)" -eq 0 ]; then "$@"; else sudo -n -E "$@"; fi; }; '
        f"bin=$(realpath {shlex.quote(binary)}); "
        "work=$(mktemp -d /tmp/hwq_rocprof_queue_trace.XXXXXX); "
        "trap 'as_root rm -rf \"$work\"' EXIT; "
        f'cp -r {shlex.quote(hwq_rocprof_wrapper_dir)}/. "$work"/ && cd "$work" && '
        f"as_root env PATH={shlex.quote(rock_dir + '/bin')}:${{PATH}} "
        f"LD_LIBRARY_PATH={shlex.quote(ld)} "
        "DEBUG_HIP_DYNAMIC_QUEUES=2 "
        'bash run_profiler_test.sh "$bin" results/profiler_run'
    )
    result = target_executor.run(f"bash -c {shlex.quote(inner)}", timeout=_TIMEOUT)
    text = (result.stdout or "") + "\n" + (result.stderr or "")
    assert "PASS" in text, f"hwq rocprof queue trace printed no PASS (exit={result.exit_code}):\n{text[-4000:]}"

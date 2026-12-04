# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Trace ``hwq_multistream_throughput_bench`` under rocprofv3, or rocprof, then analyze the trace.

Usage: ``python3 run_profiler.py <hwq_multistream_throughput_bench> <output_dir>``. The bench runs with
``DEBUG_HIP_DYNAMIC_QUEUES`` (default 2), the trace lands under ``<output_dir>``, and the exit status is
the profiler's when it fails, otherwise ``analyze_traces.py``'s.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

# --enforce-pass stays off: rocprof overhead dominates both stream counts,
# so the throughput ratio is not an HWQ signal.
STREAMS = 8
KERNELS = 16
ITERS = 64


def _profiler_cmd(binary: str, out: str) -> list[str] | None:
    """Return the profiler command line, or None when neither profiler is on ``PATH``."""
    bench = [binary, f"--streams={STREAMS}", f"--kernels={KERNELS}", f"--iters={ITERS}"]
    if shutil.which("rocprofv3"):
        return ["rocprofv3", "--kernel-trace", "--output-format", "csv", "-d", out, "--", *bench]
    if shutil.which("rocprof"):
        return ["rocprof", "--stats", "-o", os.path.join(out, "rocprof.csv"), *bench]
    return None


def main() -> int:
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <hwq_multistream_throughput_bench> <output_dir>", file=sys.stderr)
        return 2
    binary, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    os.environ["DEBUG_HIP_DYNAMIC_QUEUES"] = os.environ.get("DEBUG_HIP_DYNAMIC_QUEUES") or "2"
    cmd = _profiler_cmd(binary, out)
    if cmd is None:
        print("No rocprofv3/rocprof in PATH; the queue trace did not run.", flush=True)
        return 1
    status = subprocess.call(cmd)
    if status < 0:
        print(f"{cmd[0]} was killed by signal {-status}; the trace was not analyzed.", file=sys.stderr, flush=True)
        # Shell convention: death by signal N exits 128 + N.
        return 128 - status
    if status:
        print(f"{cmd[0]} exited with {status}; the trace was not analyzed.", file=sys.stderr, flush=True)
        return status
    analyzer = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyze_traces.py")
    return subprocess.call([sys.executable, analyzer, out, str(STREAMS), str(KERNELS)])


if __name__ == "__main__":
    raise SystemExit(main())

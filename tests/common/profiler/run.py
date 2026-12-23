# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""No-output stall watcher on top of ``start_background(log_path=...)`` and ``poll()``.

A hang is detected as "no new output for N seconds", not by a wall limit alone: a profiled run that still writes output
is slow, one that writes nothing is stuck. The watcher stops the command (the executor signals it; the node-side
``profiler_node.py run`` wrapper then kills the command's whole process group) and reports why.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import time

from framework.common.helpers import ExecutionResult


@dataclass(frozen=True)
class WatchedResult:
    """Result of a watched command: the executor's result plus why the watcher stopped it ("" = it ended itself)."""

    result: ExecutionResult
    stopped: str


def run_watched(
    executor,
    command: str,
    *,
    timeout: float,
    stall: float,
    log_path: str,
    poll_s: float = 2.0,
    label: str | None = None,
) -> WatchedResult:
    """Run *command* in the background; stop it after *stall* s without output or *timeout* s in total."""
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    handle = executor.start_background(command, log_path=log_path, console_label=label)
    t0 = time.monotonic()
    last_size, last_change, stopped = -1, t0, ""
    while handle.poll() is None:
        time.sleep(poll_s)
        now = time.monotonic()
        try:
            size = os.path.getsize(log_path)
        except OSError:
            size = 0
        if size != last_size:
            last_size, last_change = size, now
        if now - last_change > stall:
            stopped = f"no output for {stall:.0f} s"
            break
        if now - t0 > timeout:
            stopped = f"no exit within {timeout:.0f} s"
            break
    return WatchedResult(handle.stop(timeout=60.0), stopped)

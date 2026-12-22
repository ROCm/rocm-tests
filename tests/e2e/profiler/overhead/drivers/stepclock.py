# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Timed-span stamps the overhead drivers print with their result line (standard library only; PyTorch optional).

The cases count trace records inside the timed steps only (warm-up, model load and compilation excluded) and report
start-up and finalization apart from the steady state:

- ``measure_boot_ns=<t0>:<t1>``: CLOCK_BOOTTIME (rocprofv3's trace clock) at the start of the first and the end of the
  last timed step; ranks: the earliest start and the latest end over the ranks;
- ``startup_s``: process start (``/proc/self/stat`` start time, the same clock) to the first timed step; ranks: the
  slowest rank;
- ``run_s``: process start to the result line, so the case can take the job's remaining time as finalization;
- ``steps_ms=<a,b,...>``: every timed step in milliseconds; ranks: the slowest rank at each step.
"""

from __future__ import annotations

import os
import time


def boot_ns() -> int:
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def proc_start_s() -> float:
    """This process's start in CLOCK_BOOTTIME seconds (0 when /proc cannot be read)."""
    try:
        with open("/proc/self/stat") as f:
            rest = f.read().rsplit(")", 1)[1].split()
        return int(rest[19]) / os.sysconf("SC_CLK_TCK")
    except (OSError, IndexError, ValueError):
        return 0.0


class Span:
    """Stamps of one process's timed steps: ``begin()`` before the first timed step, ``end()`` after the last."""

    def __init__(self) -> None:
        self.t0 = 0
        self.t1 = 0

    def begin(self) -> None:
        if not self.t0:
            self.t0 = boot_ns()

    def end(self) -> None:
        self.t1 = boot_ns()

    def startup_s(self) -> float:
        p = proc_start_s()
        return round(self.t0 / 1e9 - p, 3) if p and self.t0 else -1.0


def fields(span: Span, steps_ms: list[float], dist=None, torch=None) -> str:
    """The stamp fields of the result line; with *dist* (torch.distributed, initialised) and *torch*, reduced over the
    ranks (call on every rank; every rank must pass the same number of steps)."""
    t0, t1, st = span.t0, span.t1, span.startup_s()
    steps = list(steps_ms)
    if dist is not None and torch is not None and dist.is_initialized() and dist.get_world_size() > 1:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        v = torch.tensor([float(x) for x in steps] or [0.0], dtype=torch.float64, device=dev)
        dist.all_reduce(v, op=dist.ReduceOp.MAX)
        steps = [float(x) for x in v.tolist()] if steps else []
        a = torch.tensor([float(-t0), float(t1), float(st)], dtype=torch.float64, device=dev)
        dist.all_reduce(a, op=dist.ReduceOp.MAX)
        t0, t1, st = int(-a[0].item()), int(a[1].item()), float(a[2].item())
    p = proc_start_s()
    run_s = round(boot_ns() / 1e9 - p, 3) if p else -1.0
    return (
        f"measure_boot_ns={t0}:{t1} startup_s={st:.3f} run_s={run_s:.3f} "
        f"steps_ms={','.join(f'{x:.3f}' for x in steps)}"
    )

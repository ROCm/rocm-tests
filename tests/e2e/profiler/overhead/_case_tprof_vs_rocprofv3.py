# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.profiler against rocprofv3 for the same data (kernel records) on the same training step.

Runs (drivers/torch_prof_bench.py, a bf16 transformer layer forward, backward and optimizer step), one each: no
profiler (600 s limit), torch.profiler with CPU and GPU activity (600 s), rocprofv3 --kernel-trace --marker-trace with
CSV output (900 s). Measurement: the median step time of each and the kernels each recorded (torch.profiler's GPU
events, rocprofv3's kernel records); the times are reported only. The unprofiled run must exit 0 with a step time
(else INFRA_ERROR). Oracle: both profiled runs exit 0 (a crash after the result line is a failure too) with a step
time; the torch.profiler run has GPU events (none: FAIL ``tprof_no_gpu_events``, the known clock-domain defect only on a
host that was suspended since boot, CLOCK_BOOTTIME more than 1 s ahead of CLOCK_MONOTONIC) and the rocprofv3 run kernel
records (none: FAIL ``rocprofv3_no_kernel_records``); otherwise the case passes with the numbers.
"""

from __future__ import annotations

from collections.abc import Mapping
import json

from tests.common.profiler.node_helper import exit_status
from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    clock_gap_checked,
    drivers,
    exit_finding,
    first_line,
    gap_known,
    records,
    torch_check,
)

KNOWN_KEYS = ("kineto_clock_gap",)


def tprof(out: str) -> tuple[float | None, int | str | None]:
    """(median_ms, gpu_events) of a TPROF line: (None, None) without a readable line, gpu_events '-' when the line
    has no such field."""
    line = first_line(out, "TPROF ")
    try:
        j = json.loads(line[len("TPROF ") :]) if line else None
    except ValueError:
        j = None
    if not isinstance(j, dict):
        return None, None
    return j.get("median_ms"), j.get("gpu_events", "-")


def judge(a, b, be, c, k, gap: float, rcs: Mapping[str, int | None] | None = None) -> Verdict:
    """a, b, c: median step ms of the unprofiled, torch.profiler and rocprofv3 runs; be: torch.profiler's GPU events
    (None without a TPROF line, '-' for a line without the field); k: rocprofv3's kernel records (None: no trace read);
    rcs: exit status per run ("none", "tprof", "rocprofv3"; missing = 0)."""
    rc = {"none": 0, "tprof": 0, "rocprofv3": 0, **(rcs or {})}
    ev = {
        "none_ms": a,
        "torch_profiler_ms": b,
        "torch_profiler_gpu_events": be,
        "rocprofv3_ms": c,
        "rocprofv3_kernels": k,
        "exit_status": {x: exit_status.describe(r) for x, r in rc.items()},
    }
    metrics = {key: float(v) for key, v in ev.items() if isinstance(v, (int, float))}
    ctl = exit_status.judge_exit(rc["none"], profiled=False, where="none")
    if ctl is not None or a is None:
        why = ctl.detail if ctl is not None else "it printed no TPROF line"
        return Verdict(
            INFRA_ERROR, reason=f"the unprofiled run failed (the profilers are not judged): {why}", evidence=ev
        )
    bad: list[Finding] = []
    f = exit_finding(rc["tprof"], "tprof")
    if f:
        bad.append(f)
    elif b is None:
        bad.append(Finding("tprof", "no_result", "the torch.profiler run printed no TPROF line"))
    elif be in (0, "-"):
        why = "0 GPU events" if be == 0 else "no GPU event count in its TPROF line"
        gk = gap_known(gap)
        detail = f"{why} on a host suspended {gap:.1f} s since boot" if gk else f"{why} (host not suspended since boot)"
        bad.append(Finding("tprof", "tprof_no_gpu_events", detail, gk))
    f = exit_finding(rc["rocprofv3"], "rocprofv3")
    if f:
        bad.append(f)
    elif c is None:
        bad.append(Finding("rocprofv3", "no_result", "the rocprofv3 run printed no TPROF line"))
    elif not k:
        bad.append(Finding("rocprofv3", "rocprofv3_no_kernel_records", f"kernel records: {k}"))
    if bad:
        return Verdict(FAIL, findings=bad, evidence=ev, metrics=metrics)
    return Verdict(PASS, evidence=ev, metrics=metrics, reported=[f"measurement: {ev}"])


def run(ctx: CaseContext) -> Verdict:
    bad = torch_check(ctx)
    if bad:
        return bad
    b = drivers(ctx, "torch_prof_bench.py")
    py = ctx.torch_python
    none = ctx.run([py, b, "none", "train"], cwd=ctx.work, timeout=600, label="none")
    tp = ctx.run([py, b, "cuda", "train"], cwd=ctx.work, timeout=600, label="tprof")
    r = ctx.path("r")
    rv = ctx.run(
        [
            ctx.rocprofv3,
            "--kernel-trace",
            "--marker-trace",
            "-f",
            "csv",
            "-d",
            r,
            "-o",
            "run",
            "--",
            py,
            b,
            "none",
            "train",
        ],
        cwd=ctx.work,
        timeout=900,
        label="rocprofv3",
    )
    a, _ = tprof(none.output)
    bm, be = tprof(tp.output)
    c, _ = tprof(rv.output)
    k = records(ctx, "counts", r).get("csv", {}).get("kernel")
    ctx.rm(r)
    ctx.log(f"none_ms={a} torch_profiler_ms={bm} (gpu_events={be}) rocprofv3_ms={c} (kernels={k})")
    gap = float(ctx.facts().get("clock_gap_s") or 0.0)
    rcs = {"none": none.rc, "tprof": tp.rc, "rocprofv3": rv.rc}
    return clock_gap_checked(judge(a, bm, be, c, k, gap, rcs), gap)

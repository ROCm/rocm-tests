# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.profiler against rocprofv3 for the same data (kernel records) on the same training step.

Runs (drivers/torch_prof_bench.py, a bf16 transformer layer forward, backward and optimizer step), one each: no
profiler (600 s limit), torch.profiler with CPU and GPU activity (600 s), rocprofv3 --kernel-trace --marker-trace with
CSV output (900 s). Measurement: the median step time of each and the kernels each recorded (torch.profiler's GPU
events, rocprofv3's kernel records); reported only. The unprofiled run must give a step time (else INFRA_ERROR).
On a host that was suspended since boot (CLOCK_BOOTTIME more than 1 s ahead of CLOCK_MONOTONIC) a torch.profiler run
with no GPU events is the known clock-domain defect (FAIL known); otherwise the case passes with the numbers.
"""

from __future__ import annotations

import json

from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import clock_gap_checked, drivers, first_line, records, torch_check

KNOWN_KEYS = ("kineto_clock_gap",)
GAP_MIN_S = 1.0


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


def judge(a, b, be, c, k, gap: float) -> Verdict:
    ev = {
        "none_ms": a,
        "torch_profiler_ms": b,
        "torch_profiler_gpu_events": be,
        "rocprofv3_ms": c,
        "rocprofv3_kernels": k,
    }
    metrics = {key: float(v) for key, v in ev.items() if isinstance(v, (int, float))}
    if a is None:
        return Verdict(INFRA_ERROR, reason="the unprofiled run printed no TPROF line", evidence=ev)
    if be in (None, 0) and gap > GAP_MIN_S:  # no TPROF line counts as 0 events, a line without the field does not
        f = Finding(
            "tprof", "gpu_events", f"0 GPU events on a host suspended {gap:.1f} s since boot", "kineto_clock_gap"
        )
        return Verdict(FAIL, findings=[f], evidence=ev, metrics=metrics)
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
    return clock_gap_checked(judge(a, bm, be, c, k, gap), gap)

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Harness check: two identical unprofiled configurations must be shown equivalent within 1%.

20 runs of api_overhead_bench launch 20000 1 (20,000 launches, one thread) in 10 pairs; each pair's order of A and B is
shuffled with a fixed seed (as the overhead harness does), so neither label is tied to a slot. The difference B/A - 1
and its 95% interval come from the area's timing method, ``_rounds.interval`` (each pair is a round: Student-t interval
on the paired per-round log ratios, the same function the overhead cases call; judged once). Oracle (equivalence):
every run gives a result; PASS when the interval lies inside -1..+1%; FAIL when the interval excludes 0 and the point
estimate is 1% or more (the two labels differ by more than the tolerance); otherwise INCONCLUSIVE (the run cannot
resolve 1%: a wide interval).
"""

from __future__ import annotations

import random
import re

from tests.common.profiler.verdict import INCONCLUSIVE, INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler import _rounds
from tests.e2e.profiler._context import CaseContext

RUNS = 20
LIMIT_PCT = 1.0
SEED = 20261211
NS = re.compile(r"ns_per_op=([0-9.]+)")


def paired(labels: list[int], values: list[float | None]) -> tuple[float | None, float | None, float | None]:
    """(difference B/A - 1 in %, interval low, interval high) of the runs in order (labels 0 = A, 1 = B; runs 2i and
    2i + 1 are pair i) with ``_rounds.interval``: a time metric, A the baseline, one round per pair, judged once."""
    jobs = [
        {"mode": "AB"[lab], "round": i // 2, "rc": 0, "value": v}
        for i, (lab, v) in enumerate(zip(labels, values, strict=True))
        if v is not None
    ]
    ci = _rounds.interval(jobs, "A", "B", "value", kind="time", looks=1)
    return ci["point"], ci["lo"], ci["hi"]


def judge(d: float, lo: float, hi: float) -> str:
    """PASS (CI inside the tolerance), FAIL (CI excludes 0 and the offset reaches the tolerance) or INCONCLUSIVE."""
    if lo > -LIMIT_PCT and hi < LIMIT_PCT:
        return PASS
    if (hi < 0 or lo > 0) and abs(d) >= LIMIT_PCT:
        return "FAIL"
    return INCONCLUSIVE


def order(runs: int, seed: int = SEED) -> list[int]:
    """Labels (0 = A, 1 = B) of the runs: pairs, each pair's order shuffled with a fixed seed."""
    rng = random.Random(seed)  # nosec B311 - reproducible run order, not security
    out: list[int] = []
    for _ in range(runs // 2):
        out += rng.sample([0, 1], 2)
    return out


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["api_overhead_bench"]
    labels = order(RUNS)
    values: list[float | None] = []
    for r, lab in enumerate(labels, 1):
        rr = ctx.run([exe, "launch", "20000", "1"], cwd=ctx.work, timeout=300, label=f"r{r}_{'AB'[lab]}")
        m = NS.search(rr.output or "")
        values.append(float(m.group(1)) if m and rr.rc == 0 else None)
    n = sum(v is not None for v in values)
    if n != RUNS:
        return Verdict(INFRA_ERROR, reason=f"api_overhead_bench gave a result (exit 0) in {n} of {RUNS} runs")
    d, lo, hi = paired(labels, values)
    if d is None or lo is None or hi is None:
        return Verdict(INFRA_ERROR, reason="no paired interval from the runs")
    ev = {
        "diff_pct": d,
        "ci_lo": lo,
        "ci_hi": hi,
        "pairs": RUNS // 2,
        "method": "_rounds.interval (paired per-round log ratios, Student-t, 95%)",
        "order": "".join("AB"[x] for x in labels),
        "values_ns": values,
        "limit_pct": LIMIT_PCT,
    }
    ctx.log(str(ev))
    metrics = {"baseline_vs_baseline_diff_pct": d, "baseline_vs_baseline_ci_lo": lo, "baseline_vs_baseline_ci_hi": hi}
    v = judge(d, lo, hi)
    if v == PASS:
        return Verdict.from_findings([], evidence=ev, metrics=metrics)
    if v == INCONCLUSIVE:
        return Verdict(
            INCONCLUSIVE,
            reason=f"cannot resolve {LIMIT_PCT}%: diff {d}%, 95% CI [{lo}, {hi}] is not inside +-{LIMIT_PCT}% and "
            "does not show a difference of the tolerance",
            evidence=ev,
            metrics=metrics,
        )
    return Verdict.from_findings([Finding("", "baseline_differs", str(ev))], evidence=ev, metrics=metrics)

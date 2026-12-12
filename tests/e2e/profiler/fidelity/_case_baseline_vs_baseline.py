# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Harness check: two identical unprofiled configurations must be shown equivalent within 1%.

20 runs of api_overhead_bench launch 20000 1 (20,000 launches, one thread) in 10 pairs; each pair's order of A and B is
shuffled with a fixed seed (as the overhead harness does), so neither label is tied to a slot. Oracle (equivalence):
every run gives a result; PASS when the bootstrap 95% confidence interval (2,000 resamples, fixed seed) of the median
difference B/A - 1 lies inside -1..+1%; FAIL when the interval excludes 0 and the median difference is 1% or more (the
two labels differ by more than the tolerance); otherwise INCONCLUSIVE (the run cannot resolve 1%: a wide interval).
"""

from __future__ import annotations

import random
import re
import statistics

from tests.common.profiler.verdict import INCONCLUSIVE, INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext

RUNS = 20
LIMIT_PCT = 1.0
SEED = 20261211
NS = re.compile(r"ns_per_op=([0-9.]+)")


def bootstrap(a: list[float], b: list[float]) -> tuple[float, float, float]:
    """(median difference %, CI low, CI high) with the script's resampling (seed 0, 2,000 resamples)."""
    d = 100 * (statistics.median(b) / statistics.median(a) - 1)
    rng = random.Random(0)  # nosec B311 - reproducible resampling, not security
    bs = []
    for _ in range(2000):
        ra = [rng.choice(a) for _ in a]
        rb = [rng.choice(b) for _ in b]
        bs.append(100 * (statistics.median(rb) / statistics.median(ra) - 1))
    bs.sort()
    return float(f"{d:.2f}"), float(f"{bs[50]:.2f}"), float(f"{bs[1949]:.2f}")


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
    vals: dict[int, list[float]] = {0: [], 1: []}
    labels = order(RUNS)
    for r, lab in enumerate(labels, 1):
        rr = ctx.run([exe, "launch", "20000", "1"], cwd=ctx.work, timeout=300, label=f"r{r}_{'AB'[lab]}")
        m = NS.search(rr.output or "")
        if m:
            vals[lab].append(float(m.group(1)))
    n = len(vals[0]) + len(vals[1])
    if n != RUNS or not vals[0] or not vals[1]:
        return Verdict(INFRA_ERROR, reason=f"api_overhead_bench gave a result in {n} of {RUNS} runs")
    d, lo, hi = bootstrap(vals[0], vals[1])
    ev = {
        "diff_pct": d,
        "ci_lo": lo,
        "ci_hi": hi,
        "n": f"{len(vals[0])}+{len(vals[1])}",
        "order": "".join("AB"[x] for x in labels),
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

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Robust statistics for baseline-vs-profiled comparison (stdlib only).

The unit of replication is a *process run*: each run is reduced to the median
of its measured iterations, and overhead is the ratio of medians across runs.
Iterations inside one run are correlated (same allocator state, same clocks),
so bootstrapping over runs rather than pooled iterations gives an honest CI.
"""

from collections.abc import Sequence
from dataclasses import dataclass
import random
import statistics

PASS = "PASS"
FAIL = "FAIL"
INCONCLUSIVE = "INCONCLUSIVE"
REPORT = "REPORT_ONLY"
# process runs per side for a gated PASS or FAIL: with 3 the percentile bootstrap of the run medians covers about 90%
# at the limit (about 5% wrong verdicts each side), with 5 about 97%
MIN_RUNS = 5


def median(values: Sequence[float]) -> float:
    return statistics.median(values)


def mad(values: Sequence[float]) -> float:
    m = median(values)
    return median([abs(v - m) for v in values])


def overhead_pct(baseline: float, profiled: float) -> float:
    """Slowdown of a time metric, in percent (positive = profiled is slower)."""
    if baseline <= 0:
        return float("inf")
    return (profiled / baseline - 1.0) * 100.0


def bootstrap_overhead_ci(
    baseline_runs: Sequence[float],
    profiled_runs: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> list[float]:
    """Percentile CI of overhead_pct(median(base), median(prof)) resampling runs."""
    rng = random.Random(seed)  # nosec B311 - seeded bootstrap resampling, not a secret
    samples = []
    for _ in range(n_boot):
        b = [rng.choice(baseline_runs) for _ in baseline_runs]
        p = [rng.choice(profiled_runs) for _ in profiled_runs]
        samples.append(overhead_pct(median(b), median(p)))
    samples.sort()
    lo = samples[int((alpha / 2) * (n_boot - 1))]
    hi = samples[int((1 - alpha / 2) * (n_boot - 1))]
    return [lo, hi]


@dataclass
class Comparison:
    baseline_median: float
    profiled_median: float
    overhead_pct: float
    ci_pct: list[float]
    baseline_rel_mad_pct: float
    n_baseline: int
    n_profiled: int
    threshold_pct: float | None
    verdict: str

    def to_dict(self):
        return dict(self.__dict__)


def compare(
    baseline_runs: Sequence[float],
    profiled_runs: Sequence[float],
    threshold_pct: float | None,
    seed: int = 0,
) -> Comparison:
    """Verdict rules.

    PASS          the upper CI bound is within the threshold
    FAIL          the lower CI bound exceeds the threshold
    INCONCLUSIVE  the CI straddles the threshold (more repeats needed), or fewer than MIN_RUNS runs on a side
    REPORT_ONLY   no threshold for this mode
    """
    b_med, p_med = median(baseline_runs), median(profiled_runs)
    ovh = overhead_pct(b_med, p_med)
    ci = bootstrap_overhead_ci(baseline_runs, profiled_runs, seed=seed)
    rel_mad = (mad(baseline_runs) / b_med * 100.0) if b_med > 0 else float("inf")
    if threshold_pct is None:
        verdict = REPORT
    elif min(len(baseline_runs), len(profiled_runs)) < MIN_RUNS:
        verdict = INCONCLUSIVE  # fewer runs: the interval does not hold its 95% level
    elif ci[1] <= threshold_pct:
        verdict = PASS
    elif ci[0] > threshold_pct:
        verdict = FAIL
    else:
        verdict = INCONCLUSIVE
    return Comparison(b_med, p_med, ovh, ci, rel_mad, len(baseline_runs), len(profiled_runs), threshold_pct, verdict)


def run_steady_median(host_s: Sequence[float], trim_first: int = 0) -> float:
    values = list(host_s)[trim_first:]
    if not values:
        raise ValueError("no measured iterations")
    return median(values)

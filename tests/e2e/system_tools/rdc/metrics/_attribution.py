# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Decide whether RDC reports each GPU's profiler metrics from the right GPU.

Nothing here touches hardware: the input is ``rdci dmon -t`` text plus whether
amd-smi saw each GPU busy, so the verdicts can be unit-tested without a GPU.

RDC refreshes a value less often than ``rdci`` prints a row, so rows are reduced
to one sample per GPU and timestamp before anything is counted.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
import re
import statistics

# Active cycles relative to a GPU's own idle value.
ACTIVE_MIN_RATIO = 10.0
IDLE_MAX_RATIO = 3.0
# SIMD utilization is a 0-1 fraction.
SIMD_ACTIVE_MIN = 0.1
SIMD_IDLE_MAX = 0.05

TIMESTAMP_FORMAT = "%a %b %d %H:%M:%S %Y"

# "0  Mon Dec 28 08:54:22 2026  2225057.000  0.000". Rows without a value yet
# print N/A and no timestamp, so they do not match.
_ROW_RE = re.compile(r"^\s*(\d+)\s+([A-Z][a-z]{2} [A-Z][a-z]{2}\s+\d+ \d{2}:\d{2}:\d{2} \d{4})\s+(\S+)\s+(\S+)\s*$")


@dataclass(frozen=True)
class Sample:
    """One RDC refresh for one GPU."""

    gpu: int
    timestamp: datetime
    cycles: float
    simd: float | None = None


@dataclass(frozen=True)
class Disagreement:
    """A sample that contradicts what amd-smi reported for the same GPU."""

    sample: Sample
    reason: str


def parse_dmon(output: str) -> list[Sample]:
    """Parse ``rdci dmon -t -e <active cycles>,<simd utilization>`` output.

    Repeated rows collapse to the last one printed for a GPU and timestamp.
    """
    samples: dict[tuple[int, datetime], Sample] = {}
    for line in output.splitlines():
        match = _ROW_RE.match(line)
        if not match or match.group(3) == "N/A":
            continue
        gpu = int(match.group(1))
        timestamp = datetime.strptime(match.group(2), TIMESTAMP_FORMAT)
        simd = None if match.group(4) == "N/A" else float(match.group(4))
        samples[(gpu, timestamp)] = Sample(gpu, timestamp, float(match.group(3)), simd)
    return sorted(samples.values(), key=lambda s: (s.timestamp, s.gpu))


def idle_baselines(samples: Iterable[Sample]) -> dict[int, float]:
    """Median active cycles of each GPU over its idle samples."""
    by_gpu: dict[int, list[float]] = {}
    for sample in samples:
        by_gpu.setdefault(sample.gpu, []).append(sample.cycles)
    return {gpu: statistics.median(values) for gpu, values in by_gpu.items()}


def idle_reference(samples: Iterable[Sample]) -> float:
    """Typical active-cycle count of an idle GPU: the median of the per-GPU medians.

    One GPU with an odd reading, low or high, does not move it. With only two
    GPUs the median is their mean, which a wrong GPU would raise, so the lower
    one is used.
    """
    medians = list(idle_baselines(samples).values())
    return min(medians) if len(medians) == 2 else statistics.median(medians)


def check_sample(
    sample: Sample,
    *,
    busy: bool,
    baseline: float,
    check_simd: bool = True,
    simd_required: bool = False,
) -> str | None:
    """Return why *sample* contradicts amd-smi, or ``None`` when they agree.

    Args:
        sample: RDC values for one GPU.
        busy: Whether amd-smi saw this GPU busy over the same period.
        baseline: Idle active-cycle count to compare against.
        check_simd: False for a GPU running someone else's job, which may be
            busy without using the SIMDs.
        simd_required: Whether a busy GPU must report SIMD utilization at all.
    """
    ratio = sample.cycles / max(baseline, 1.0)
    cycles = f"{sample.cycles:.0f} active cycles is {ratio:.1f}x the idle baseline of {baseline:.0f}"
    if busy:
        if ratio < ACTIVE_MIN_RATIO:
            return f"amd-smi busy, RDC idle: {cycles}"
        if check_simd and sample.simd is None and simd_required:
            return "amd-smi busy, RDC reports no SIMD utilization"
        if check_simd and sample.simd is not None and sample.simd < SIMD_ACTIVE_MIN:
            return f"amd-smi busy, RDC SIMD utilization only {sample.simd:.3f}"
        return None

    if ratio > IDLE_MAX_RATIO:
        return f"amd-smi idle, RDC busy: {cycles}"
    if check_simd and sample.simd is not None and sample.simd > SIMD_IDLE_MAX:
        return f"amd-smi idle, RDC SIMD utilization {sample.simd:.3f}"
    return None


class StreakTracker:
    """Report a GPU once it disagrees for *limit* refreshes in a row."""

    def __init__(self, limit: int) -> None:
        """Set how many consecutive disagreements count as a failure."""
        self._limit = limit
        self._streaks: dict[int, list[Disagreement]] = {}

    def add(self, sample: Sample, reason: str | None) -> Disagreement | None:
        """Record one refresh; return the first of the streak when it reaches the limit."""
        if reason is None:
            self._streaks.pop(sample.gpu, None)
            return None
        streak = self._streaks.setdefault(sample.gpu, [])
        streak.append(Disagreement(sample, reason))
        return streak[0] if len(streak) == self._limit else None

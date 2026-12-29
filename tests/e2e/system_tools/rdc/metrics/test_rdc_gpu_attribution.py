# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""RDC profiler metrics must come from the GPU they are reported for (ROCM-32632).

RDC could return another GPU's counters, with a success status, for the first
GPU queried after rdcd started. Loading every GPU equally hides that, because the
other GPU is just as busy. These tests load one GPU at a time and compare RDC
with amd-smi, which does not use the profiler.

The load is a half-precision ``rocblas-bench`` GEMM, which raises both
``RDC_FI_PROF_ACTIVE_CYCLES`` and ``RDC_FI_PROF_SIMD_UTILIZATION``.

GPUs that are already busy with another job are not loaded.

When amd-smi is unclear about a GPU, RDC has nothing to be compared with. That is
recorded and never counts as a failure; a test skips if it could judge no load.
Disagreements found before that, or before any other early stop, still fail it.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/system_tools/:
    layer.runtime, ci.nightly, e2e.stack, os.linux

Explicit markers: hw.multi_gpu (overrides hw.gpu), gpu_count("ALL"), runtime.*;
the soak also overrides ci.nightly with ci.weekly.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
import logging
import os
import time

import pytest

from framework.reporting.allure_reporter import step
from tests.e2e.system_tools.rdc.metrics._attribution import (
    StreakTracker,
    check_sample,
    idle_baselines,
    idle_reference,
)
from tests.e2e.system_tools.rdc.metrics._rdc_node import RdcNode

logger = logging.getLogger(__name__)

# The short tests take two refreshes per GPU, and both have to be wrong.
_REFRESHES = 2
_SOAK_STREAK = 3
_SOAK_SECS = int(os.environ.get("ROCM_TEST_RDC_SOAK_SECS") or 900)
_SOAK_MIN_SECS_PER_GPU = 45
# Upper bound on one GEMM in the short tests; it is normally stopped long before.
_LOAD_MAX_SECS = 600


@dataclass
class _Report:
    """What a test found, kept until every GPU has had its turn."""

    problems: list[str] = field(default_factory=list)  # RDC disagrees with amd-smi
    unclear: list[str] = field(default_factory=list)  # amd-smi gave nothing to compare with
    judged: int = 0  # loads that could be compared

    def text(self) -> str:
        """Every problem, then whatever could not be judged."""
        lines = ["RDC disagrees with amd-smi:", *self.problems]
        if self.unclear:
            lines += ["Not judged:", *self.unclear]
        return "\n".join(lines)


@contextmanager
def _verdict() -> Iterator[_Report]:
    """Give the test its result once, so no skip or error can hide a disagreement."""
    report = _Report()
    try:
        yield report
    except (Exception, pytest.fail.Exception, pytest.skip.Exception) as exc:
        if not report.problems:
            raise
        pytest.fail(f"{report.text()}\nThe test then stopped early: {exc}")
    if report.problems:
        pytest.fail(report.text())
    if not report.judged:
        pytest.skip("no load could be judged:\n" + "\n".join(report.unclear))
    if report.unclear:
        logger.warning("Passed, but some loads were not judged:\n%s", "\n".join(report.unclear))


def _check_idle(node: RdcNode, context: str, report: _Report) -> dict[int, float] | None:
    """Sample every GPU before loading any; return idle baselines, or None if too few are idle.

    Idle GPUs are compared with each other, so one that reports a busy GPU's
    counters is caught here. Readings that fail do not count towards a baseline.
    """
    window = node.sample(node.indices, after=node.now(), refreshes=_REFRESHES)
    idle = [sample for sample in window.samples if window.busy[sample.gpu] is False]
    if len({sample.gpu for sample in idle}) < 2:
        report.unclear.append(f"{context}: fewer than 2 GPUs stayed idle; amd-smi busy: {window.busy}")
        return None

    reference = idle_reference(idle)
    baselines = dict.fromkeys(node.indices, reference)
    found = node.judge(window, baselines, StreakTracker(_REFRESHES))
    report.problems += [node.describe(item, context) for item in found]
    clean = [sample for sample in idle if check_sample(sample, busy=False, baseline=reference) is None]
    return baselines | idle_baselines(clean)


@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count("ALL")
@pytest.mark.runtime.medium
def test_rdc_prof_metrics_follow_loaded_gpu(rdc_node: RdcNode):
    """Each GPU, queried first on a fresh rdcd, reads idle before its load and active during it."""
    targets = rdc_node.idle_gpus()
    skipped = [str(gpu) for gpu in rdc_node.gpus if gpu not in targets]
    if skipped:
        logger.warning("Not loading GPUs already busy with another job: %s", ", ".join(skipped))

    with _verdict() as report:
        for gpu in targets:
            with step(f"Load only {gpu}"), rdc_node.daemon():
                # The first query after rdcd starts is the one that could bind to the wrong GPU.
                rdc_node.sample([gpu.index], after=rdc_node.now())
                baselines = _check_idle(rdc_node, f"{gpu} queried first, before its load", report)
                if baselines is None:
                    continue

                with rdc_node.load(gpu, _LOAD_MAX_SECS) as loaded_from:
                    window = rdc_node.sample(rdc_node.indices, after=loaded_from, refreshes=_REFRESHES)
                found = rdc_node.judge(window, baselines, StreakTracker(_REFRESHES), loaded=gpu)
                report.problems += [rdc_node.describe(item, f"load on GPU {gpu.index}") for item in found]
                if window.busy[gpu.index]:
                    report.judged += 1
                else:
                    report.unclear.append(f"load on {gpu}: amd-smi did not show it busy throughout")


@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count("ALL")
@pytest.mark.runtime.fast
def test_rdc_first_gpu_not_aliased(rdc_node: RdcNode):
    """RDC's GPU 0 stays idle while only the kernel's first GPU is busy."""
    first = rdc_node.kernel_first
    queried_first = rdc_node.gpus[0]
    if first == queried_first:
        pytest.skip(f"{first} is first in both orders, so it cannot be mistaken for another GPU")
    idle = rdc_node.idle_gpus()
    if queried_first not in idle:
        pytest.skip(f"{queried_first} is busy with another job")

    with _verdict() as report, rdc_node.daemon():
        baselines = _check_idle(rdc_node, "before any load", report)
        if baselines is None:
            return
        if first in idle:
            with rdc_node.load(first, _LOAD_MAX_SECS) as loaded_from:
                window = rdc_node.sample(rdc_node.indices, after=loaded_from, refreshes=_REFRESHES)
            loaded = first
        else:
            logger.warning("%s is already busy with another job; using that as the load", first)
            window = rdc_node.sample(rdc_node.indices, after=rdc_node.now(), refreshes=_REFRESHES)
            loaded = None

        found = rdc_node.judge(window, baselines, StreakTracker(_REFRESHES), loaded=loaded)
        report.problems += [rdc_node.describe(item, f"load on GPU {first.index}") for item in found]
        if window.busy[first.index] and window.busy[queried_first.index] is False:
            report.judged += 1
        else:
            report.unclear.append(f"load on {first}: another job changed the load; amd-smi busy: {window.busy}")


@pytest.mark.ci.weekly
@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count("ALL")
@pytest.mark.runtime.medium
def test_rdc_prof_metrics_soak(rdc_node: RdcNode):
    """One rdcd keeps agreeing with amd-smi while the load moves across the GPUs in series.

    Runs for ``ROCM_TEST_RDC_SOAK_SECS`` (default 900), and always covers every
    idle GPU at least once.
    """
    targets = rdc_node.idle_gpus()
    secs_per_gpu = max(_SOAK_MIN_SECS_PER_GPU, _SOAK_SECS // len(targets))
    tracker = StreakTracker(_SOAK_STREAK)

    with _verdict() as report, rdc_node.daemon():
        baselines = _check_idle(rdc_node, "before any load", report)
        if baselines is None or report.problems:
            return

        end = time.monotonic() + _SOAK_SECS
        turn = 0
        while turn < len(targets) or time.monotonic() < end:
            gpu = targets[turn % len(targets)]
            turn += 1
            turn_end = time.monotonic() + secs_per_gpu
            refreshes = judged = 0
            with step(f"Turn {turn}: load only {gpu}"), rdc_node.load(gpu, secs_per_gpu + _LOAD_MAX_SECS) as start:
                after = dict.fromkeys(rdc_node.indices, start)
                while time.monotonic() < turn_end or refreshes < _SOAK_STREAK:
                    window = rdc_node.sample(rdc_node.indices, after=after)
                    after = window.latest()
                    new = sum(1 for sample in window.samples if sample.gpu == gpu.index)
                    refreshes += new
                    judged += new if window.busy[gpu.index] else 0
                    found = rdc_node.judge(window, baselines, tracker, loaded=gpu)
                    if found:
                        context = f"load on GPU {gpu.index}, first of {_SOAK_STREAK} in a row"
                        report.problems += [rdc_node.describe(item, context) for item in found]
                        return
            if judged >= _SOAK_STREAK:
                report.judged += 1
            else:
                report.unclear.append(f"turn {turn}, load on {gpu}: amd-smi showed it busy for {judged} refreshes")
            logger.info("Turn %d: %s judged on %d of %d refreshes", turn, gpu, judged, refreshes)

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

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/system_tools/:
    layer.runtime, ci.nightly, e2e.stack, os.linux

Explicit markers: hw.multi_gpu (overrides hw.gpu), gpu_count("ALL"), runtime.*;
the soak also overrides ci.nightly with ci.weekly.
"""

from __future__ import annotations

import logging
import os
import time

import pytest

from framework.reporting.allure_reporter import step
from tests.e2e.system_tools.rdc.metrics._attribution import Sample, StreakTracker, idle_baselines, idle_floor
from tests.e2e.system_tools.rdc.metrics._rdc_node import RdcNode, Window

logger = logging.getLogger(__name__)

# The short tests take two refreshes per GPU, and both have to be wrong.
_REFRESHES = 2
_SOAK_STREAK = 3
_SOAK_SECS = int(os.environ.get("ROCM_TEST_RDC_SOAK_SECS") or 900)
_SOAK_MIN_SECS_PER_GPU = 45
# Upper bound on one GEMM in the short tests; it is normally stopped long before.
_LOAD_MAX_SECS = 600


def _idle_samples(window: Window) -> list[Sample]:
    samples = [sample for sample in window.samples if window.busy[sample.gpu] is False]
    if len({sample.gpu for sample in samples}) < 2:
        pytest.skip(f"fewer than 2 GPUs stayed idle while the baseline was taken: {window.busy}")
    return samples


def _check_idle(node: RdcNode, context: str) -> tuple[dict[int, float], list[str]]:
    """Sample every GPU before loading any; return idle baselines and any problems.

    Idle GPUs are compared with the lowest idle reading, so one that reports a
    busy GPU's counters is caught here and cannot set its own baseline.
    """
    window = node.sample(node.indices, after=node.now(), refreshes=_REFRESHES)
    idle = _idle_samples(window)
    floor = idle_floor(idle)
    found = node.judge(window, dict.fromkeys(node.indices, floor), StreakTracker(_REFRESHES))
    flagged = {disagreement.sample.gpu for disagreement in found}
    baselines = dict.fromkeys(node.indices, floor)
    baselines.update({gpu: value for gpu, value in idle_baselines(idle).items() if gpu not in flagged})
    return baselines, [node.describe(disagreement, context) for disagreement in found]


@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count("ALL")
@pytest.mark.runtime.medium
def test_rdc_prof_metrics_follow_loaded_gpu(rdc_node: RdcNode):
    """Each GPU, queried first on a fresh rdcd, reads idle before its load and active during it."""
    targets = rdc_node.idle_gpus()
    skipped = [str(gpu) for gpu in rdc_node.gpus if gpu not in targets]
    if skipped:
        logger.warning("Not loading GPUs already busy with another job: %s", ", ".join(skipped))

    problems: list[str] = []
    for gpu in targets:
        with step(f"Load only {gpu}"), rdc_node.daemon():
            # The first query after rdcd starts is the one that could bind to the wrong GPU.
            rdc_node.sample([gpu.index], after=rdc_node.now())
            baselines, idle_problems = _check_idle(rdc_node, f"{gpu} queried first, before its load")
            problems += idle_problems

            with rdc_node.load(gpu, _LOAD_MAX_SECS) as loaded_from:
                window = rdc_node.sample(rdc_node.indices, after=loaded_from, refreshes=_REFRESHES)
            assert window.busy[gpu.index], f"amd-smi did not show {gpu} busy throughout its own load"
            found = rdc_node.judge(window, baselines, StreakTracker(_REFRESHES), loaded=gpu)
            problems += [rdc_node.describe(item, f"load on GPU {gpu.index}") for item in found]

    assert not problems, "RDC disagrees with amd-smi:\n" + "\n".join(problems)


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

    with rdc_node.daemon():
        baselines, problems = _check_idle(rdc_node, "before any load")
        if first in idle:
            with rdc_node.load(first, _LOAD_MAX_SECS) as loaded_from:
                window = rdc_node.sample(rdc_node.indices, after=loaded_from, refreshes=_REFRESHES)
            loaded = first
        else:
            logger.warning("%s is already busy with another job; using that as the load", first)
            window = rdc_node.sample(rdc_node.indices, after=rdc_node.now(), refreshes=_REFRESHES)
            loaded = None

    if not window.busy[first.index] or window.busy[queried_first.index] is not False:
        pytest.skip(f"another job changed the load during sampling; amd-smi busy: {window.busy}")
    found = rdc_node.judge(window, baselines, StreakTracker(_REFRESHES), loaded=loaded)
    problems += [rdc_node.describe(item, f"load on GPU {first.index}") for item in found]
    assert not problems, "RDC disagrees with amd-smi:\n" + "\n".join(problems)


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

    with rdc_node.daemon():
        baselines, problems = _check_idle(rdc_node, "before any load")
        assert not problems, "RDC disagrees with amd-smi:\n" + "\n".join(problems)

        end = time.monotonic() + _SOAK_SECS
        turn = 0
        while turn < len(targets) or time.monotonic() < end:
            gpu = targets[turn % len(targets)]
            turn += 1
            turn_end = time.monotonic() + secs_per_gpu
            refreshes = 0
            with step(f"Turn {turn}: load only {gpu}"), rdc_node.load(gpu, secs_per_gpu + _LOAD_MAX_SECS) as start:
                after = dict.fromkeys(rdc_node.indices, start)
                while time.monotonic() < turn_end or refreshes < _SOAK_STREAK:
                    window = rdc_node.sample(rdc_node.indices, after=after)
                    after = window.latest()
                    refreshes += sum(1 for sample in window.samples if sample.gpu == gpu.index)
                    assert window.busy[gpu.index], f"amd-smi did not show {gpu} busy throughout its own load"
                    found = rdc_node.judge(window, baselines, tracker, loaded=gpu)
                    details = "\n".join(rdc_node.describe(item, f"load on GPU {gpu.index}") for item in found)
                    assert not found, f"RDC disagreed with amd-smi {_SOAK_STREAK} times in a row, first at:\n{details}"
            logger.info("Turn %d: %s agreed with amd-smi over %d refreshes", turn, gpu, refreshes)

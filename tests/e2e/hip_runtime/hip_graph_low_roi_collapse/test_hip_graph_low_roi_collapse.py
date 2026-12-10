# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""HIP graph low-ROI collapse tests.

A HIP graph whose kernels are too small to profit from several streams should be folded
onto one stream by the runtime, instead of paying for barrier packets and completion
signals between near-empty kernels.

Validates:
- Collapse removes cross-stream barriers on tiny dependent graphs and does not slow launches down.
- Collapsed and multi-stream replay produce identical results; collapse is faster.
- Collapse benefit grows with graph width, and node ordering holds at every point.
- Fixed cost per ``hipGraphLaunch`` stays low, separated from per-node dispatch cost.
- The collapse gate keeps wide or heavy graphs multi-stream and collapses small ones.
- Back-to-back packet submission neither drops nor repeats a launch.
- A real PyFR 2D couette flow run emits fewer barriers and steps faster with collapse on.

The workloads in ``src/`` only produce numbers; ``tools/driver.py`` makes every pass/fail
decision, so thresholds change without a rebuild.
"""

from __future__ import annotations

import re

import pytest

# The driver's exit code when the machine cannot host the run.
_SKIP_EXIT = 2


def _assert_passed(result, subcommand: str) -> None:
    """Fail with the driver's tail output; skip when the driver reports the node cannot host the run."""
    if result.exit_code == _SKIP_EXIT:
        reason = next((ln for ln in result.stdout.splitlines() if ln.startswith("[SKIP]")), "[SKIP] unsupported node")
        pytest.skip(reason)
    assert result.ok, (
        f"{subcommand} failed (exit={result.exit_code}):\n"
        f"stdout (tail): {result.stdout[-3000:]}\nstderr (tail): {result.stderr[-1000:]}"
    )
    # Anchored, and at least one check: a verdict over zero checks proves nothing was verified.
    verdict = re.search(
        rf"^\[PASS\] {re.escape(subcommand)}: ([1-9][0-9]*) check\(s\) passed$", result.stdout, re.MULTILINE
    )
    assert verdict, f"{subcommand} printed no pass verdict:\n{result.stdout[-1500:]}"
    assert "[FAIL]" not in result.stdout, f"{subcommand} reported a failed check:\n{result.stdout[-1500:]}"


@pytest.mark.ci.weekly
@pytest.mark.runtime.medium
def test_pyfr_couette_collapse_throughput(hgl_run, pyfr_case: dict):
    """Collapse must cut barrier packets on real PyFR graphs and raise the step rate."""
    result = hgl_run("pyfr", "--venv", pyfr_case["venv"], "--case-dir", pyfr_case["case_dir"], timeout=3600.0)
    _assert_passed(result, "pyfr")


@pytest.mark.runtime.fast
def test_tiny_graph_deps_collapse(hgl_run):
    """Tiny dependent kernels: collapse emits no barriers and keeps hipGraphLaunch cheap."""
    _assert_passed(hgl_run("tiny_deps", timeout=900.0), "tiny_deps")


@pytest.mark.runtime.fast
def test_collapse_correctness(hgl_run):
    """Collapsed and multi-stream replay compute the same answers; collapse is faster."""
    _assert_passed(hgl_run("correctness", timeout=900.0), "correctness")


@pytest.mark.runtime.fast
def test_barrier_cost_sweep(hgl_run):
    """Ordering holds at every point and collapse pays off more as the graph widens."""
    _assert_passed(hgl_run("barrier_cost", timeout=1500.0), "barrier_cost")


@pytest.mark.runtime.fast
def test_launch_latency_fixed_cost(hgl_run):
    """Fixed cost per hipGraphLaunch, fitted over node count, stays within its ceiling."""
    _assert_passed(hgl_run("launch_latency", timeout=900.0), "launch_latency")


@pytest.mark.runtime.fast
def test_topology_collapse_decisions(hgl_run):
    """The gate collapses small graphs, keeps heavy ones multi-stream, and queues agree."""
    _assert_passed(hgl_run("topology", timeout=1200.0), "topology")


@pytest.mark.runtime.fast
def test_aql_gap_stress(hgl_run):
    """Back-to-back dispatch with and without gaps drops and repeats no launch."""
    _assert_passed(hgl_run("aql_stress", timeout=1200.0), "aql_stress")

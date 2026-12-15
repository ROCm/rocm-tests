# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Partition GEMM autotune tests.

GEMM on a GPU split into compute partitions (SPX, DPX, QPX, CPX) must stay correct, and a
PyTorch TunableOp results file must stay usable when the partition mode changes.

Ported from:   private source withheld
Upstream ref:  private source withheld; approval recorded
Ported on:     2026-12-15
OSS license:   not applicable (no third-party code)

Validates:
    1. A TunableOp CSV tuned in SPX is reused unchanged in CPX; the GEMM results stay finite
       and within atol/rtol 2e-2 of a fresh tune made in CPX. A slower replay still passes; a
       shape that also fails on the fresh tune is ignored.
    2. Two slices of one GPU: a tune made while the neighbor slice is busy is rejected, two
       tuners that share one filename are rejected without touching the idle baseline, and a
       replay with tuning off hits the idle file.
    3. On the smallest slice, a GEMM that fits matches a CPU reference, a GEMM larger than the
       slice fails for memory or an unsupported algorithm, a small GEMM still runs, and dmesg
       shows no GPU fault.
    4. In SPX, DPX, QPX and CPX the device count, CU count and HBM per slice match the mode, a
       stock GEMM matches the CPU reference on every slice, and no tuning file appears.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/hip_runtime/partition_gemm_autotune/:
    hw.gpu, layer.runtime, ci.weekly, e2e.stack, os.linux
Overridden for the module: hw.multi_gpu with gpu_count("all"), because the compute mode is
node-wide.

Explicit markers per test function:
    runtime.medium

Supported hardware: Instinct GPUs that switch between SPX, DPX, QPX and CPX.
Supported OS: Linux. Environment: bare metal, exclusive node; root or passwordless sudo for
``amd-smi set`` and ``dmesg``.

The tests change the node's compute mode and the framework puts it back when the module ends.
``tools/driver.py`` only runs workloads and judges them; every pass/fail rule lives there.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest

from tests.e2e.hip_runtime.partition_gemm_autotune._constants import (
    CONCURRENT_TIMEOUT,
    LOW_CLEARANCE_TIMEOUT,
    PHASE_TIMEOUT,
    REPORT_TIMEOUT,
    SHORT_TIMEOUT,
    STOCK_MODES,
    STOCK_TIMEOUT,
)
from tests.e2e.hip_runtime.partition_gemm_autotune._helpers import line_matches, memory_partition

if TYPE_CHECKING:
    from framework.common.helpers import ExecutionResult

# The driver's exit code when the node cannot run the check at all.
_PRECONDITION_EXIT = 2

# Every partition on every card is needed, and the mode switch holds the node.
pytestmark = [
    pytest.mark.hw.multi_gpu,
    pytest.mark.gpu_count("all"),
    pytest.mark.xdist_group("partition_gemm_autotune"),
]


def _assert_driver_ok(result: ExecutionResult, step: str) -> None:
    """Fail with the driver's output tail; a node that cannot run the check is a failure, not a skip."""
    if result.exit_code == _PRECONDITION_EXIT:
        pytest.fail(
            f"{step}: the node cannot run this check (exit {_PRECONDITION_EXIT}):\n"
            f"stdout (tail): {result.stdout[-2000:]}\nstderr (tail): {result.stderr[-1000:]}"
        )
    assert result.ok, (
        f"{step} failed (exit={result.exit_code}):\n"
        f"stdout (tail): {result.stdout[-3000:]}\nstderr (tail): {result.stderr[-1000:]}"
    )


@pytest.mark.runtime.medium
def test_partition_gemm_autotune_cache_reuse(pga_run, pga_workdir: str, compute_partition, target_executor):
    """A TunableOp CSV tuned in SPX is used unchanged in CPX and keeps every GEMM valid."""
    art = f"{pga_workdir}/cache_reuse"
    compute_partition.set("spx")
    memory = memory_partition(target_executor).replace("\n", ",") or "-"
    _assert_driver_ok(pga_run("cache-phase", "--tag", "source", "--art", art, timeout=PHASE_TIMEOUT), "source phase")
    compute_partition.set("cpx")
    _assert_driver_ok(
        pga_run("cache-phase", "--tag", "baseline", "--art", art, timeout=PHASE_TIMEOUT), "baseline phase"
    )
    _assert_driver_ok(pga_run("cache-phase", "--tag", "foreign", "--art", art, timeout=PHASE_TIMEOUT), "foreign phase")
    report = pga_run(
        "cache-report", "--art", art, "--original", "SPX", "--target", "CPX", "--memory", memory, timeout=REPORT_TIMEOUT
    )
    _assert_driver_ok(report, "cache-report")
    out = report.stdout
    assert line_matches(r"verdict: USED_WITHOUT_BREAK", out), f"foreign CSV was not used cleanly:\n{out[-2000:]}"
    # Anchored, and at least one row: a verdict over zero judged shapes proves nothing was reused.
    assert re.search(r"^\d+x\d+x\d+\s+USED_OK\s", out, re.MULTILINE), f"no shape reused the CSV:\n{out[-2000:]}"
    assert line_matches(r"file: left_existing_file_unchanged", out), f"the foreign CSV was rewritten:\n{out[-2000:]}"


@pytest.mark.runtime.medium
def test_partition_gemm_autotune_concurrent(pga_run, pga_workdir: str, compute_partition):
    """Concurrent tuners on two slices: only the idle, unshared file is a baseline, and replay hits it."""
    compute_partition.set("cpx")
    result = pga_run("concurrent", "--art", f"{pga_workdir}/concurrent", timeout=CONCURRENT_TIMEOUT)
    _assert_driver_ok(result, "concurrent")
    out = result.stdout
    for pattern in (
        r"verdict: PASS",
        r"unique_busy: reject timed_while_neighbor_busy",
        r"baseline_idle: publish idle_unique_file",
        r"shared: reject shared_path",
        r"baseline_unchanged: True",
        r"replay: reused",
    ):
        assert line_matches(pattern, out), f"missing line {pattern!r}:\n{out[-2000:]}"


@pytest.mark.runtime.medium
def test_partition_large_gemm_low_clearance(pga_run, pga_workdir: str, compute_partition):
    """On the smallest slice a fitting GEMM is correct, an oversize one fails cleanly, and dmesg stays quiet."""
    before = f"{pga_workdir}/dmesg_before.txt"
    _assert_driver_ok(pga_run("dmesg", "--out", before, timeout=SHORT_TIMEOUT), "dmesg before")
    compute_partition.set("cpx")
    result = pga_run(
        "low-clearance",
        "--art",
        f"{pga_workdir}/low_clearance",
        "--dmesg-before",
        before,
        timeout=LOW_CLEARANCE_TIMEOUT,
    )
    _assert_driver_ok(result, "low-clearance")
    out = result.stdout
    for pattern in (r"verdict: PASS", r"fit: match( .*)?", r"oversize: (oom|unsupported_algo)", r"dmesg_hits: 0"):
        assert line_matches(pattern, out), f"missing line {pattern!r}:\n{out[-2000:]}"


@pytest.mark.runtime.medium
@pytest.mark.parametrize("mode", STOCK_MODES)
def test_partition_stock_gemm(pga_run, pga_workdir: str, compute_partition, mode: str):
    """Each compute mode exposes the right slices, and a stock GEMM is correct on all of them."""
    compute_partition.set("spx")
    spx_devices = f"{pga_workdir}/spx_devices.json"
    _assert_driver_ok(pga_run("devices", "--out", spx_devices, timeout=SHORT_TIMEOUT), "SPX device listing")
    compute_partition.set(mode)
    result = pga_run(
        "stock", "--mode", mode, "--spx-devices", spx_devices, "--art", f"{pga_workdir}/stock", timeout=STOCK_TIMEOUT
    )
    _assert_driver_ok(result, f"stock {mode}")
    out = result.stdout
    assert line_matches(r"verdict: PASS", out), f"{mode} did not pass:\n{out[-2000:]}"
    # The two numbers of each pair must be equal: devices got/expected, cu got/expected.
    assert line_matches(
        rf"{mode.upper()}: devices (\d+)/\1 cu (\d+)/\2", out
    ), f"{mode} geometry line is missing or unequal:\n{out[-2000:]}"

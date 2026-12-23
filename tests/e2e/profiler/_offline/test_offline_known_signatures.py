# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the area's known-defect signatures that several sub-areas use: the signal-pool crash (a SIGSEGV
whose failure-handler PC line or a stack frame names rocprofiler-sdk's pool release), the torch.profiler cost keys,
and a gated comparison that names the known defect its excess is (``_rounds.conclude``). No GPU required."""

from __future__ import annotations

import pytest

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE
from tests.e2e.profiler import _case_fork_child_buffer_file as fork, _rounds as rounds
from tests.e2e.profiler._constants import (
    INTERMITTENT_KNOWN,
    KNOWN_DEFECTS,
    SIGNAL_POOL_RELEASE,
    TPROF_GPU_ACTIVITY_COST_KEY,
    TPROF_STOP_STALL_KEY,
)

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

PC_LINE = (
    "*** SIGSEGV received at time=1765000000 on cpu 3 ***\n"
    "PC: @     0x7066e27952f4  (unknown)  rocprofiler::common::container::pool<>::release()\n"
)
GDB_FRAME = (
    "#2  0x00007f in rocprofiler::common::container::pool<rocprofiler::hsa::signal_t>::release(unsigned long) ()"
)


def test_signal_pool_signature_needs_the_frame_and_sigsegv():
    assert SIGNAL_POOL_RELEASE.key in KNOWN_DEFECTS
    assert SIGNAL_POOL_RELEASE.key in INTERMITTENT_KNOWN
    for rc in (139, -11):
        assert SIGNAL_POOL_RELEASE.matches(rc, PC_LINE)
        assert SIGNAL_POOL_RELEASE.matches(rc, GDB_FRAME)
    # a SIGSEGV with no frame, another signal, or the pool's clear warning (no crash) is not the signature
    assert not SIGNAL_POOL_RELEASE.matches(139, "*** SIGSEGV received at time=1 ***\nPC: @ 0x1 (unknown) (unknown)")
    assert not SIGNAL_POOL_RELEASE.matches(134, PC_LINE)
    assert not SIGNAL_POOL_RELEASE.matches(
        139, "W1216 pool.hpp:195] Pool object at index 1 is still in use during pool clear"
    )
    assert not SIGNAL_POOL_RELEASE.matches(139, "")


def _keys(name, rc, txt):
    r = fork.result(name, rc, "PARENT parent_pid=100 ok=0\n" + txt, {"subdirs": ["100"], "csv_lines": {}})
    return [(c, fork.known_key(name, c, r)) for c, _ in fork.checks(name, r)]


def test_370_signal_pool_crash_in_any_run_only_with_its_frame():
    # the kernel-trace control crashed in the signal pool: its failure is the known crash
    assert _keys("kernel_csv_exit", -11, PC_LINE) == [("program_failed", SIGNAL_POOL_RELEASE.key)]
    # in a trigger run the crash also costs the parent's records
    assert _keys("compiler_csv_exit", -11, PC_LINE) == [
        ("program_failed", SIGNAL_POOL_RELEASE.key),
        ("parent_records_lost", SIGNAL_POOL_RELEASE.key),
    ]
    # a SIGSEGV with no frame printed (no failure handler line, no stack) stays new
    assert _keys("kernel_csv_exit", -11, "*** SIGSEGV received at time=1 ***\n") == [("program_failed", None)]
    assert "signal_pool_release_crash" in fork.KNOWN_KEYS


def test_torch_profiler_cost_keys_are_area_keys():
    assert {TPROF_STOP_STALL_KEY, TPROF_GPU_ACTIVITY_COST_KEY} <= set(KNOWN_DEFECTS)


def test_a_comparison_names_the_known_defect_of_its_excess():
    over = {"state": "over", "text": "+20% (limit 15%)", "known": TPROF_GPU_ACTIVITY_COST_KEY}
    v = rounds.conclude([], {"window": over, "window_after": {"state": "ok", "text": "+0.1%"}})
    assert v.status == FAIL
    assert [(f.where, f.check, f.known) for f in v.findings] == [("window", "over_limit", TPROF_GPU_ACTIVITY_COST_KEY)]
    # only the named comparison: another rule over its limit stays new
    v = rounds.conclude([], {"window": over, "window_recovery": {"state": "over", "text": "never"}})
    assert sorted((f.where, f.known) for f in v.findings) == [
        ("window", TPROF_GPU_ACTIVITY_COST_KEY),
        ("window_recovery", None),
    ]
    # a known excess with another rule straddling its limit: FAIL known, the straddle reported and more rounds asked
    v = rounds.conclude([], {"window": over, "window_after": {"state": "band", "text": "+0.9% (-0.2..2.0)"}})
    assert v.status == FAIL
    assert v.evidence.get("ci_straddles")
    assert rounds.more_rounds(v)
    # within the limit the key does nothing
    ok = dict(over, state="ok")
    assert rounds.conclude([], {"window": ok}).status == "PASS"
    assert rounds.conclude([], {"window": dict(over, state="band")}).status == INCONCLUSIVE

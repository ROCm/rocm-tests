# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the PyTorch sub-area's signature-bound known keys: rpo_197's SIGSEGV at exit in rocprofiler-sdk's
queue teardown, rpo_350's signal-flush exit race (schema abort or a hang with the flush on the stack), and a lab
oracle result with more than one known key. No GPU required."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

from tests.e2e.profiler.pytorch import _lab, _lab_oracles as o
from tests.e2e.profiler.pytorch._cases import CASES, KNOWN_DEFECTS

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

DRIVERS = pathlib.Path(__file__).resolve().parents[1] / "drivers"
CARVE_LINE = "carveout mode={m} rc={rc} | CARVE ratio matmul={r} linear=1.10 (1.00 = carve-out had no effect)\n"
TEARDOWN = (
    "  crash: rocprofv3 finalizing after signal 0\n"
    "  crash: *** SIGSEGV received at time=1 ***\n"
    "  crash: PC: @     0x7f  (unknown)  rocr::HSA::hsa_signal_wait_relaxed()\n"
)


def _carve(rows):
    return "".join(CARVE_LINE.format(m=m, rc=rc, r=r) + extra for m, rc, r, extra in rows)


def test_p12_teardown_segv_is_known_only_after_the_ratio_with_its_frame():
    case = next(c for c in CASES if c.scenario == "p12")
    assert "cu_mask_stream_exit_segv" in case.known
    assert "cu_mask_stream_exit_segv" in KNOWN_DEFECTS
    rows = [
        ("none", 0, "1.13", ""),
        ("--kernel-trace", 139, "1.13", TEARDOWN),
        ("--sys-trace", 139, "1.01", TEARDOWN),
        ("--hip-runtime-trace", 139, "1.13", TEARDOWN),
    ]
    v, ev = o.p12(_carve(rows))
    assert v == "FAIL"
    assert "new" not in ev
    assert ev["known"] == "carveout_lost_queue_replacement;cu_mask_stream_exit_segv"
    assert sorted(f.known for f in _lab.to_verdict(case, v, ev).findings) == [
        "carveout_lost_queue_replacement",
        "cu_mask_stream_exit_segv",
    ]
    # the same SIGSEGV without the frame, or with no ratio printed (died before its result), stays new
    v, ev = o.p12(_carve([rows[0], ("--kernel-trace", 139, "1.13", "  crash: *** SIGSEGV received ***\n")]))
    assert ev["new"] == "run_failed:kernel-trace(rc=139)"
    assert "known" not in ev
    no_ratio = "carveout mode=--kernel-trace rc=139 | \n" + TEARDOWN
    v, ev = o.p12(_carve([rows[0]]) + no_ratio)
    assert ev["new"].startswith("run_failed:kernel-trace(rc=139)")
    assert "known" not in ev
    # an abort with the frame is not the SIGSEGV
    v, ev = o.p12(_carve([rows[0], ("--kernel-trace", 134, "1.13", TEARDOWN)]))
    assert "known" not in ev


def _driver(monkeypatch, tmp_path):
    helper = pathlib.Path(__file__).resolve().parents[4] / "common" / "profiler" / "node_helper"
    monkeypatch.syspath_prepend(str(helper))
    monkeypatch.syspath_prepend(str(DRIVERS))
    monkeypatch.setattr(sys, "argv", ["interaction_driver.py", str(tmp_path / "out")])
    spec = importlib.util.spec_from_file_location("interaction_driver", DRIVERS / "interaction_driver.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_350_signal_flush_exit_race_only_with_its_signature(monkeypatch, tmp_path):
    d = _driver(monkeypatch, tmp_path)
    key = d.FLUSH_EXIT_KEY
    assert key in KNOWN_DEFECTS
    flush = {"frames": ["#0 in nanosleep", "#3 in rocprofiler::registration::finalize()", "#5 in exit"]}
    other = {"frames": ["#0 in poll", "#1 in main"]}

    def res(**run):
        return {"kernel": {"signals": dict({"stacks": []}, **run)}}

    # a hang with the flush or the SDK's finalize on a recorded stack
    assert d.classify("signals", "kernel", "hang", "rc124", res(stacks=[flush]))[0] == key
    # a hang with another stack, or none (no gdb), stays new
    assert d.classify("signals", "kernel", "hang", "rc124", res(stacks=[other]))[0] == ""
    assert d.classify("signals", "kernel", "hang", "rc124", res())[0] == ""
    # the schema abort: the checks it cut short carry the key; with no abort they keep the handler key
    detail = "not reached: process ended by rc-6 (signal 6)"
    assert d.classify("signals", "kernel", "signal_resethand", detail, res(flush_exit_abort=True))[0] == key
    assert d.classify("signals", "kernel", "signal_resethand", detail, res())[0] == "signal_handlers_replaced"
    # without rocprofv3's signal handlers the race cannot happen: not tagged
    assert (
        d.classify("signals", "kernel_nosig", "hang", "rc124", {"kernel_nosig": {"signals": {"stacks": [flush]}}})[0]
        == ""
    )
    assert ("signals", d.SIGNAL_MODES, key) in d.KNOWN_RULES
    # a hung signals run records the program's own stack too (the race hangs the program, not a fork child)
    src = (DRIVERS / "interaction_driver.py").read_text()
    assert 'if case == "signals":' in src
    assert "stacks.record(p.pid, OUT / mode / case)" in src
    assert d.FLUSH_EXIT_ABORT.search("F1214 generateRocpd.cpp:315] ... ROCPD_STATUS_ERROR_SQL_SCHEMA_INVALID_VERSION")
    assert d.FLUSH_EXIT_ABORT.search("Error loading schema versions file /x: yaml-cpp: error at line 1, column 1")


def test_a_lab_result_with_two_known_keys_gives_one_finding_each():
    case = next(c for c in CASES if c.scenario == "p12")
    v = _lab.to_verdict(case, "FAIL", {"known": "a_key;b_key", "x": 1})
    assert [(f.check, f.known) for f in v.findings] == [("a_key", "a_key"), ("b_key", "b_key")]
    v = _lab.to_verdict(case, "FAIL", {"known": "a_key", "new": "thing"})
    assert sorted((f.check, f.known) for f in v.findings) == [("a_key", "a_key"), ("new", None)]


def test_lab_scenarios_declare_their_cost_keys():
    by = {c.scenario: c for c in CASES if c.scenario}
    assert by["t02"].known == ("tprof_gpu_activity_cost",)
    assert by["t04"].known == ("tprof_stop_stall",)
    assert by["com01b"].known == ("sys_trace_allreduce_bandwidth",)

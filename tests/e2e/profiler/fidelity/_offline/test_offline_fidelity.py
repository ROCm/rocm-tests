# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the profiler fidelity sub-area (tests/e2e/profiler/fidelity/): the case table, the node-side
output reader and each case's oracle on recorded inputs. No GPU required."""

from __future__ import annotations

import ast
import importlib
import json
import os
import pathlib
import re
import sqlite3

import pytest

from tests.e2e.profiler._constants import KNOWN_DEFECTS as AREA_KNOWN
from tests.e2e.profiler._runner import expected_known, known_key_problems
from tests.e2e.profiler._subarea import SubArea, case_module, shared_programs
from tests.e2e.profiler.fidelity import _cases
from tests.e2e.profiler.fidelity.drivers import fidelity_check as fc

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

SUB = pathlib.Path(__file__).resolve().parents[1]
PKG = "tests.e2e.profiler.fidelity"


def _mod(name: str):
    return importlib.import_module(f"{PKG}.{name}")


# ---------------------------------------------------------------- case table


def test_pc_sampling_in_nightly_only_in_the_output_format_case():
    """PC-sampling sessions depend on other jobs on the node: nightly PC sampling is only rpo_11's two short runs."""
    nightly = {c.id for c in _cases.CASES if c.ci == "nightly"}
    assert "rpo_11_output_format_domains" in nightly
    assert not {i for i in nightly if "pcs" in i or "pc_sample" in i}


def test_case_ids_unique_and_public_form():
    ids = [c.id for c in _cases.CASES]
    assert len(ids) == len(set(ids))
    for i in ids:
        assert re.fullmatch(r"rpo_\d+_[a-z0-9_]+", i), i


def test_case_modules_exist_and_have_run():
    for c in _cases.CASES:
        assert callable(getattr(_mod(c.module), "run", None)), c.module


def test_case_programs_are_built_by_the_shared_build():
    progs = shared_programs()
    for c in _cases.CASES:
        for b in (*c.binaries, *c.optional):
            assert b in progs, f"{c.id}: {b} is not a program of tests/e2e/profiler/src"


def test_known_keys_used_by_the_cases_are_defined():
    """Every literal known-defect key a case module names is in the sub-area's or the area's table."""
    known = {**AREA_KNOWN, **_cases.KNOWN_DEFECTS}
    for p in SUB.glob("_case_*.py"):
        tree = ast.parse(p.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id.startswith("KNOWN") for t in node.targets
            ):
                for s in ast.walk(node.value):
                    if (
                        isinstance(s, ast.Constant)
                        and isinstance(s.value, str)
                        and re.fullmatch(r"[a-z0-9_]+", s.value)
                    ):
                        assert s.value in known, f"{p.name}: {s.value}"


def test_subarea_builds_without_key_clash():
    sub = SubArea.here(str(SUB / "conftest.py"), known_defects=_cases.KNOWN_DEFECTS, stage=("drivers",))
    assert sub.package == PKG
    assert set(_cases.KNOWN_DEFECTS) <= set(sub.known())


def test_expected_known_keys_come_from_each_case_module():
    sub = SubArea.here(str(SUB / "conftest.py"), known_defects=_cases.KNOWN_DEFECTS, stage=("drivers",))

    def module_of(c):
        return case_module(c, sub)

    assert known_key_problems(_cases.CASES, module_of, sub.known(), sub.conditional()) == []
    exp = {c.id: expected_known(c, module_of(c), sub.known(), sub.conditional()) for c in _cases.CASES}
    assert exp["rpo_15_child_processes"] == ("fork_handler_deadlock",)
    # its module also tags the clock-gap defect, which needs a host suspended since boot
    assert exp["rpo_50_kineto_with_rocprof_sys"] == ("kineto_under_rocprof_sys",)
    assert set(_cases.KNOWN_DEFECTS) <= set().union(*exp.values())


def test_public_gate_in_sub_area_files():
    """No tracker keys, finding numbers or image names of internal repositories in the committed files, nor any
    site-specific term listed (comma-separated) in ROCM_TEST_PROFILER_BLOCKED_TERMS, which is set where the tests run
    and never committed."""
    bad = re.compile(r"\b[A-Z]{2,}-\d+\b|\bF\d{1,3}(?:_|\b)|-internal\b")
    terms = [t.strip() for t in os.environ.get("ROCM_TEST_PROFILER_BLOCKED_TERMS", "").split(",") if t.strip()]
    for p in [*SUB.rglob("*.py"), pathlib.Path(__file__)]:
        text = p.read_text()
        if p == pathlib.Path(__file__):
            text = text.replace(bad.pattern, "")
        assert not bad.search(text), f"{p}: {bad.search(text).group(0)}"
        assert not [t for t in terms if t in text], p


# ---------------------------------------------------------------- node-side reader


def _write_csv(path: pathlib.Path, header: list[str], rows: list[list]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(",".join(header) + "\n" + "".join(",".join(str(x) for x in r) + "\n" for r in rows))


def test_fidelity_check_records_and_by_pid(tmp_path):
    _write_csv(
        tmp_path / "111" / "run_kernel_trace.csv",
        ["Process_Id", "Kernel_Name", "Dispatch_Id"],
        [[111, "k_compute(float*)", 1], [111, "k_compute(float*)", 2], [111, "__amd_rocclr_copyBuffer", 3]],
    )
    _write_csv(tmp_path / "222" / "run_kernel_trace.csv", ["Process_Id", "Kernel_Name"], [[222, "child_kernel", ""]])
    _write_csv(tmp_path / "111" / "run_memory_copy_trace.csv", ["Kind"], [["x"], ["y"]])
    db = tmp_path / "run_results.db"
    with sqlite3.connect(db) as c:
        c.execute("create table kernels(x)")
        c.executemany("insert into kernels values (?)", [(1,), (2,)])
        c.execute("create table regions(category)")
        c.executemany("insert into regions values (?)", [("KFD_PAGE_FAULT",), ("KFD_PAGE_FAULT",), ("MARKER_X",)])
    r = fc.records(str(tmp_path))
    assert r["csv"]["kernel"] == 4
    assert r["csv"]["copy"] == 2
    assert r["rocpd"]["kernel"] == 2
    assert r["rocpd"]["marker"] == 1
    assert r["rocpd"].get("unreadable", 0) == 0
    bp = fc.by_pid(str(tmp_path), ["k_compute", "copyBuffer", "child_kernel"])
    assert bp == {
        "per_pid": {
            "111": {"k_compute": 2, "copyBuffer": 1, "child_kernel": 0},
            "222": {"k_compute": 0, "copyBuffer": 0, "child_kernel": 1},
        },
        "unreadable": [],
    }
    assert fc.kfd_regions(str(tmp_path), ["KFD_PAGE_FAULT%", "%DROPPED%"]) == {
        "dbs": 1,
        "unreadable": 0,
        "KFD_PAGE_FAULT%": 2,
        "%DROPPED%": 0,
    }
    assert fc.first(str(tmp_path), "memory_copy_trace.csv").endswith("111/run_memory_copy_trace.csv")


def test_fidelity_check_find_key_and_missing_pftrace(tmp_path):
    f = tmp_path / "run_config.json"
    f.write_text(json.dumps({"a": [{"b": {"perfetto_buffer_fill_policy": "ring_buffer"}}]}))
    assert fc.find_key(str(f), "fill_policy") == "ring_buffer"
    assert fc.pftrace_kernels("")["count"] == 0
    assert fc.records(str(tmp_path / "nothing")) == {}


# ---------------------------------------------------------------- oracles


def test_kernel_trace_completeness_oracle():
    m = _mod("_case_kernel_trace_completeness")
    exp = "EXPECT k_compute=1100 k_scratch=20 k_graph=40 k_managed=10 copies=400"
    tot = {"k_compute": 1100, "k_scratch": 20, "k_graph": 40, "k_managed": 10, "__amd_rocclr_copyBuffer": 100}
    assert m.judge_mode(exp, tot, 300, 0) == []
    assert m.judge_mode(exp, {**tot, "k_graph": 39}, 300, 0) == ["k_graph:39/40"]
    assert m.judge_mode(exp, tot, 299, 0) == ["copies:399/400"]
    assert m.judge_mode("", tot, 300, 0)[0] == "k_compute:1100/-1"
    assert m.judge_mode(exp, tot, 300, 134) == ["rc:134"]


def test_output_format_domains_oracle():
    m = _mod("_case_output_format_domains")
    assert m.expected_kernels("x\nEXPECT k_compute=1100 k_graph=40 copies=400\n") == 1140
    rec = {
        "csv": {"csv": {"kernel": 2160, "copy": 400}},
        "json": {"json": {"kernel": 2160, "copy": 400}},
        "pftrace": {"pftrace": {"bytes": 9, "kernel": 1140}},
        "otf2": {"otf2": {"files": 3}},
        "rocpd": {"rocpd": {"kernel": 2160, "copy": 400}},
    }
    rc = dict.fromkeys(m.FORMATS, 0)
    assert m.judge(rc, rec, 1140, 1140)[0] == []
    bad, ev = m.judge(rc, {**rec, "rocpd": {"rocpd": {"kernel": 2160, "copy": 0}}}, 1140, 1140)
    assert bad == ["rocpd:kernel=2160/2160,copy=0/400"]
    bad, ev = m.judge(rc, {**rec, "pftrace": {"pftrace": {"bytes": 9, "kernel": None}}}, 1140, 1140)
    assert bad == []
    assert ev["pftrace"].startswith("not_counted")
    assert m.judge(rc, {**rec, "otf2": {}}, 1140, 1141)[0] == ["csv:k_kernels=1140/1141", "otf2:no_files"]
    assert m.judge_pcs(0, 5) == ("no_samples_in_csv", [])
    assert m.judge_pcs(100, 99)[0] == "ok"
    assert m.judge_pcs(100, 0)[1] == ["pc_samples_rocpd=0/100"]


def test_child_processes_oracle():
    m = _mod("_case_child_processes")
    out = "PARENT reaped pid=11 status=0\nPARENT reaped pid=12 status=0\n"
    kids = m.children(out)
    assert m.traced(kids, {"11": {"child_kernel": 100}, "12": {"child_kernel": 100}}) == (2, 2, 2)
    ok = {"hung": False, "ok": 2, "reaped": 2, "exit0": 2}
    lost = {"hung": False, "ok": 0, "reaped": 2, "exit0": 2}
    f, r = m.classify({"exec-kernel": ok, "exec_exit-sys": lost, "fork_clean-kernel": lost})
    assert f == []
    assert len(r) == 2
    f, r = m.classify({"exec-sys": lost})
    assert [x.check for x in f] == ["children_without_trace"]
    assert f[0].known is None
    in_handler = [{"pid": 7, "child": True, "fork_handler": True, "note": "", "file": "/w/x.child7.stack.txt"}]
    no_gdb = [{"pid": 7, "child": True, "fork_handler": False, "note": "gdb not installed", "file": "f"}]
    elsewhere = [{"pid": 7, "child": True, "fork_handler": False, "note": "", "file": "/w/x.child7.stack.txt"}]
    f, r = m.classify(
        {
            "fork_clean-sys": {**ok, "hung": True, "stacks": in_handler},
            "exec-kernel": {**ok, "hung": True, "stacks": in_handler},
            "fork_clean-kernel": {**ok, "hung": True, "stacks": no_gdb},
            "exec_exit-sys": {**ok, "hung": True, "stacks": elsewhere},
            "exec_exit-kernel": {**ok, "hung": True},
        }
    )
    # known only with a fork child's stack in the SDK fork handler, in any case; a stackless hang stays new and says why
    assert [(x.where, x.known) for x in f] == [
        ("fork_clean-sys", "fork_handler_deadlock"),
        ("exec-kernel", "fork_handler_deadlock"),
        ("fork_clean-kernel", None),
        ("exec_exit-sys", None),
        ("exec_exit-kernel", None),
    ]
    assert "stack not captured: gdb not installed" in f[2].detail
    assert "not in rocprofiler-sdk's fork handler" in f[3].detail
    assert "stack not captured" in f[4].detail
    f, r = m.classify({"fork_clean-kernel": {"hung": False, "ok": 0, "reaped": 2, "exit0": 0}})
    assert f == []
    assert len(r) == 2
    f, r = m.classify({"exec_exit-kernel": {"hung": False, "ok": 0, "reaped": 2, "exit0": 1}})
    assert [x.check for x in f] == ["children_failed"]


def test_perfetto_oracles():
    m = _mod("_case_perfetto_fill_policy")
    assert m.judge("ring_buffer", 40, True) == []
    assert m.judge("discard", 0, True) == ["option_not_forwarded", "ring_buffer_file_unreadable"]
    assert m.judge("", None, False) == ["option_not_forwarded"]
    b = _mod("_case_perfetto_buffer_loss")
    assert b.judge("default", 40000, 40000, 0, 0) is None
    assert b.judge("buffer_2mb", 40000, 9671, 1, 0) is None
    f = b.judge("buffer_2mb", 40000, 9671, 0, 0)
    assert f.check == "silent_loss"
    assert f.known == "perfetto_silent_loss"
    assert b.judge("default", 40000, 39000, 0, 0).known is None
    assert b.judge("shmem_4kb", 100, 15, 0, 134).check == "csv_reference"
    assert b.WARNED.search("[rocprofv3] Perfetto buffer full, records dropped")


def test_graph_and_clean_env_oracles():
    g = _mod("_case_graph_node_types")
    assert g.judge("none", 0, 0) == []
    assert g.judge("copy", 100, 100) == []
    assert g.judge("sys", 99, 0) == ["sys:kernels=99"]
    assert g.judge("copy", 100, 50) == ["copy:copies=50"]
    c = _mod("_case_child_clean_env")
    assert c.judge([("1", 0), ("2", 0)], {}) == (2, 0)
    assert c.judge([("1", 0), ("2", 1)], {"1": {"child_kernel": 100}}) == (1, 1)


def test_children_loaded_not_collecting_oracle():
    m = _mod("_case_children_loaded_not_collecting")
    out = "CHILD pid=5 kernels=100 rc=0\nCHILD pid=6 kernels=100 rc=0\nPARENT reaped pid=5 status=0\nx\n"
    assert m.signature(out) == "2 CHILD kernels=100;1 PARENT reaped status=0"
    assert m.judge(0, 0, "a", "a", "same") == (None, [])
    assert m.judge(0, 0, "a", "a", "not_run") == (None, [])
    assert m.judge(0, 1, "a", "a", "same")[0]
    assert m.judge(0, 0, "a", "a", "not_judged_sdk_off_run_failed")[0]
    assert len(m.judge(134, 0, "a", "b", "differ")[1]) == 3


def test_pc_sample_loss_oracle():
    m = _mod("_case_pc_sample_loss")
    avail = (
        "GPU: 0\n Method : host_trap\n Unit : time\n Min_Interval : 1\n Max_Interval : 18446744073709551615\n"
        " Method : stochastic\n Unit : cycles\n Min_Interval : 256\n"
    )
    lo, hi = m.host_trap_range(avail, "3")
    assert lo == 1
    assert hi > 2**63
    assert m.intervals(1, hi) == (100, 1000)
    assert m.intervals(1, 100) == (100, 100)
    assert m.intervals(500, 2000) == (500, 2000)
    assert m.host_trap_range("GPU: 0\n Method : stochastic\n Unit : cycles\n Min_Interval : 1\n", "0") is None
    # recorded sample counts (MI325X twice, MI350X, MI325X bare metal): 3.9x to 4.7x for a 10x shorter interval
    for short, long_ in ((13938, 3602), (14150, 3557), (14232, 3006), (14329, 3338)):
        assert m.judge_rates([100, 1000], {100: short, 1000: long_}, 0) == ("PASS", "")
    st, note = m.judge_rates([100, 1000], {100: 3700, 1000: 3600}, 0)  # an interval without effect
    assert st == "FAIL"
    assert note.startswith("100us_interval_gave_1.03x_the_samples_of_1000us_below_2x")
    assert m.judge_rates([100, 1000], {100: 3700, 1000: 3600}, 2) == ("PASS", "loss_reported")
    assert m.judge_rates([100, 1000], {100: 3700, 1000: 0}, 0) == ("FAIL", "no_samples_at_1000us")
    assert m.judge_rates([100], {100: 5}, 0) == ("PASS", "single_supported_interval")
    assert m.judge_rates([100], {100: 0}, 0)[0] == "FAIL"
    # only a printed non-zero lost-sample count is a loss report (no word match: "dropped" in a path is not one)
    assert m.lost_samples(["x lost_samples=12", "lost sample count: 3", "drop overflow lost"]) == 15
    assert m.lost_samples(["lost_samples=0"]) == 0
    assert m.judge_huge("2pow32_plus_1000", 4294968296, True, 5000, 0).endswith("sampled_like_a_short_interval")
    assert m.judge_huge("2pow32_plus_1000", 4294968296, True, 3, 0) == ""
    assert "generic_message" in m.judge_huge("2pow32", 4294967296, False, 0, 0)
    assert m.judge_huge("2pow32", 4294967296, False, 0, 1) == ""


def test_fault_storm_pcs_att_baseline_oracles():
    f = _mod("_case_kfd_fault_storm")
    assert f.judge(0, 0, None, 1)[0] == "fail"
    assert f.judge(10, 0, None, 1) == ("pass", "no_reference_count")
    assert f.judge(10, 0, 0, 1)[0] == "inconclusive"
    assert f.judge(95, 0, 100, 1) == ("pass", "")
    assert f.judge(50, 3, 100, 1) == ("pass", "")
    assert f.judge(50, 0, 100, 1)[0] == "fail"
    p = _mod("_case_pcs_xcc_and_code")
    assert p.judge_csv({"samples": 0}) == ["no_samples"]
    assert p.judge_csv({"samples": 9, "outside_dispatches": 0, "no_instruction": 0}) == []
    assert p.judge_csv({"samples": 9, "outside_dispatches": 1, "no_instruction": 0}) == ["outside_dispatches=1"]
    assert p.judge_json({"json_samples": 9, "json_xccs_seen": 8}, 8) == []
    assert p.judge_json({"json_samples": 9, "json_xccs_seen": 7}, 8)[0].startswith("samples_missing")
    a = _mod("_case_att_preemption")
    s = a.summary(0, {"att_files": 3, "decoded_json": 12}, "ok\nWARNING: Data Lost\n")
    assert s["data_lost"] == 1
    clean = a.summary(0, {"att_files": 3, "decoded_json": 12}, "ok")
    assert a.judge(s, clean) == "inconclusive"
    assert a.judge(clean, clean) == "pass"
    assert a.judge(clean, {**clean, "decoded_json": 0}) == "fail"
    assert a.judge(clean, a.summary(0, {"decoded_json": 2}, "decoder error: invalid trace")) == "fail"
    b = _mod("_case_baseline_vs_baseline")
    assert b.judge(1.5, 0.5, 2.0) == "FAIL"
    # recorded runs: -0.49 [-0.84, -0.06] (old rule FAIL), -1.23 [-4.44, 0.41] (old rule FAIL), -0.51 [-1.08, 0.68]
    assert b.judge(-0.49, -0.84, -0.06) == "PASS"
    assert b.judge(-1.23, -4.44, 0.41) == "INCONCLUSIVE"
    assert b.judge(-0.51, -1.08, 0.68) == "INCONCLUSIVE"
    assert b.judge(-0.5, -1.01, -0.05) == "INCONCLUSIVE"  # significant but below the tolerance
    labels = b.order(20)
    assert sorted(labels) == [0] * 10 + [1] * 10
    assert all(sorted(labels[i : i + 2]) == [0, 1] for i in range(0, 20, 2))
    assert labels != [i % 2 for i in range(20)]
    assert labels == b.order(20)


def test_measurement_helpers():
    w = _mod("_case_output_write_cost")
    summary = (
        "% time     seconds  usecs/call     calls    errors syscall\n"
        "------ ----------- ----------- --------- --------- ----------------\n"
        " 99.00    0.140000         466       300           fsync\n"
        "  1.00    0.001000          10         2           fdatasync\n"
        "100.00    0.141000                   302           total\n"
    )
    assert w.fsync_calls(summary) == 302
    assert w.fsync_calls("") == 0
    r = _mod("_case_rss_growth")
    assert r.per_million_mb(500 * 1024, 800 * 1024) == 100
    assert r.per_million_mb(500 * 1024, 600 * 1024, 1000000, 2000000) == 100
    t = _mod("_case_launch_threads")
    assert t.ns("x ns_per_op=812.5 y") == 812.5
    assert t.ns("") is None
    from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS
    from tests.e2e.profiler.fidelity import _util as u

    assert u.run_problem("none", profiled=False, rc=0, value=1.0) is None
    assert (
        u.run_problem("none", profiled=False, rc=0, value=None) == "unprofiled run none: no measurement in its output"
    )
    f = u.run_problem("kt", profiled=True, rc=134, value=None)
    assert (f.where, f.check, f.detail) == (
        "kt",
        "profiled_run_not_measured",
        "exit status 134, no measurement in its output",
    )
    assert u.run_problem("rocpd", profiled=True, rc=0, need_value=False, why="no output file in /o").detail == (
        "no output file in /o"
    )
    v = u.measurement_verdict([f, "unprofiled run none: exit status 1"], evidence={}, metrics={"x": 1.0})
    assert v.status == INFRA_ERROR
    v = u.measurement_verdict([f], evidence={}, metrics={"x": 1.0})
    assert v.status == FAIL
    assert v.findings[0].known is None
    assert u.measurement_verdict([], evidence={}, metrics={"x": 1.0}).status == PASS
    i = _mod("_case_interrupts_per_kernel")
    assert i.top({"20,181": 20000, "1,2": 5}) == "c20/s181:20000 c1/s2:5"
    img = _mod("_case_image_profiler_env")
    assert img.profiler_env("PATH=/x\nROCPROFILER_QUEUE_INTERPOSITION=0\nHSA_X=1\n") == [
        "ROCPROFILER_QUEUE_INTERPOSITION=0",
        "HSA_X=1",
    ]


def test_discard_buffer_oracle():
    m = _mod("_case_discard_buffer_policy")
    out = "DISCARD_CLIENT policy=discard buffer_bytes=8192 delivered=90000 dropped=10000 callbacks=12\n"
    line, d, x, why = m.parse(out)
    assert (d, x, why) == (90000, 10000, "")
    assert m.judge("discard", 0, line, d, x) == ""
    assert m.judge("lossless", 0, line, d, x) == "lost_10000"
    assert m.judge("discard", 0, line, 90000, 0) == "unreported_loss_10000"
    err = "F1205 07:55:00.123456 12345 buffer.hpp:163] buffer 2 too small (size=0)\n"
    line, d, x, why = m.parse(err)
    assert why.startswith("buffer.hpp:163] buffer 2 too small")
    assert m.judge("discard", 134, line, d, x) == "aborted"
    swap = (
        "E1208 10:00:00.000001 7 profiling_time.hpp:124] hsa_amd_profiling_get_dispatch_time returned dispatch times "
        "where the start time is after end time. Swapping the values\n"
    )
    assert m.parse(swap + err)[3].startswith("buffer.hpp:163] buffer 2 too small")
    assert m.parse(swap)[3].startswith("profiling_time.hpp:124]")


def test_unified_memory_oracle():
    m = _mod("_case_apu_unified_memory")
    assert m.field("UM mode=managed mib=512 ok=1 wall_ms=12.5", "ok") == "1"
    assert m.field("UM mode=managed", "ok") == ""
    c = {"dbs": 1, "faults_rec": 2048, "unmaps_rec": 2050, "bad_time": 0}
    assert m.judge_records("x1_malloc", "kfd", 1, "malloc", True, c, 2048) == []
    assert m.judge_records("x1_malloc", "kfd", 1, "malloc", False, {**c, "faults_rec": 5}, 2048) == []
    assert m.judge_records("x1_malloc", "sys", 1, "malloc", True, {**c, "unmaps_rec": 3}, 2048) == [
        "x1_malloc_sys_unmap_records_3_of_2048"
    ]
    assert m.judge_records("x0_managed", "kfd", 0, "managed", True, {**c, "bad_time": 1}, 2048) == [
        "x0_managed_kfd_records_end_before_start",
        "x0_managed_kfd_fault_records_without_xnack=2048",
    ]
    assert m.pct(100, 100, 110) == 10.0
    assert m.pct(0, 0, 5) == -1.0


def test_rocshmem_kineto_graph_oracles():
    r = _mod("_case_rocshmem_trace")
    good = [{"rank": "0", "kernels": 3, "rocshmem_records": 20, "functions": 11, "table": 11}]
    assert r.judge(0, good * 2) == ("PASS", "")
    assert r.judge(1, good)[1] == "traced_run_failed"
    assert r.judge(0, [])[1] == "no_trace_written"
    # a traced rank without kernel records was not traced: a failure of the profiled run, not of the environment
    assert r.judge(0, [{**good[0], "kernels": 0}]) == ("FAIL", "a_traced_rank_has_no_kernel_records")
    assert r.judge(0, [{**good[0], "functions": 10}])[1] == "rocSHMEM_API_calls_missing_from_the_trace"
    assert r.judge(0, [{**good[0], "functions": 8, "table": 8}])[0] == "FAIL"
    k = _mod("_case_kineto_with_rocprof_sys")
    assert k.tprof_events('TPROF {"gpu_events": 4200}') == 4200
    assert k.judge(4200, 4200, 900, 0, "", 0.0) == ("PASS", "", None)
    assert k.judge(4200, 0, 900, 0, "", 0.0) == (
        "FAIL",
        "one_tool_silently_recorded_nothing",
        "kineto_under_rocprof_sys",
    )
    assert k.judge(4200, 0, 0, 0, "", 0.0)[2] is None
    assert k.judge(4200, 0, 900, 0, "tool already registered", 0.0) == ("PASS", "conflict_reported", None)
    assert k.judge(0, 0, 900, 0, "", 5.0)[2] == "kineto_clock_gap"
    assert k.judge(0, 0, 900, 0, "", 0.0)[0] == "INFRA_ERROR"
    assert k.judge(4200, 0, 0, 127, "", 0.0)[0] == "INFRA_ERROR"
    g = _mod("_case_known_bad_control_graph")
    gc = _mod("_graph_check")
    assert g.graph_check is gc.graph_check  # the control checks the PyTorch case's own check, not a copy
    ok = graph_sessions()
    assert gc.graph_check(ok) == ("PASS", gc.graph_check(ok)[1])
    st, ev = gc.graph_check(graph_sessions(short={("graph", 256, 0, 2): 3840}))
    assert st == "FAIL"
    assert ev["race"] == "graph_256:3840/4096"
    st, ev = gc.graph_check(graph_sessions(short={("eager", 4, 0, 1): 10}))
    assert st == "FAIL"
    assert "lost" in ev
    assert gc.graph_check("nothing")[0] == "NONE"


def graph_sessions(repeats=5, short=None, rcs=None, drop=()):
    """Output of graph_profile_sessions.py: the full session set; short: {(mode, nodes, delay_ms, process): got};
    rcs: {(set, run): rc}; drop: (set, run) processes whose TORCH_GRAPH lines are missing (died before printing)."""
    gc = _mod("_graph_check")
    short, rcs = short or {}, rcs or {}
    procs = [("small", 1, gc.SMALL, 0)] + [("big", i + 1, gc.BIG, 0) for i in range(repeats)]
    procs += [("delay", i + 1, gc.BIG, 20) for i in range(gc.DELAY_RUNS)]
    out, k = [], 0
    for tag, n, sizes, d in procs:
        k += 1
        for size in sizes:
            for mode in ("graph", "eager"):
                if (tag, n) in drop:
                    continue
                r = max(8, 4096 // size)
                got = short.get((mode, size, d, k), size * r)
                out.append(
                    f"TORCH_GRAPH mode={mode} nodes={size} replays={r} expected={size * r} got={got} delay_ms={d}"
                )
        out.append(f"GRAPH_RUN set={tag} run={n} rc={rcs.get((tag, n), 0)} sizes={','.join(map(str, sizes))}")
    return "\n".join(out) + "\n"


def test_shared_graph_check_session_set_and_exit_codes():
    """The shared graph check (cases 73 and 193): every process exits 0 and every session of the set is there."""
    gc = _mod("_graph_check")
    # a process that printed every session and then crashed at exit (rc 139): not a PASS
    st, ev = gc.graph_check(graph_sessions(rcs={("big", 2): 139}))
    assert st == "FAIL"
    assert ev["run_failed"] == "big2:run_failed(rc=139)"
    # the runner's crash lines after the failed process reach the evidence (its signature can be matched)
    text = graph_sessions(rcs={("big", 2): 139})
    line = next(ln for ln in text.splitlines() if ln.startswith("GRAPH_RUN set=big run=2 "))
    text = text.replace(line, line + "\n  crash: #0 0x1 in pool<x>::release()")
    assert "pool<x>::release" in gc.graph_check(text)[1]["crash_big2"]
    # a process stopped at its time limit is a hang of the check, not a missing line
    st, ev = gc.graph_check(graph_sessions(rcs={("delay", 1): 124}))
    assert "delay1:hung(rc=124)" in ev["run_failed"]
    # both delay processes died before printing: the delay control is missing
    st, ev = gc.graph_check(graph_sessions(drop=(("delay", 1), ("delay", 2))))
    assert st == "FAIL"
    assert "graph_256_delay:0/2" in ev["missing"]
    # a single surviving 4-node session (the old check passed it): FAIL, the rest of the set is missing
    one = "TORCH_GRAPH mode=eager nodes=4 replays=1024 expected=4096 got=4096 delay_ms=0\n"
    st, ev = gc.graph_check(one)
    assert st == "FAIL"
    assert ev["missing"].startswith("process_results(no_GRAPH_RUN_lines)")
    # a missing size inside one process (it died at 1,024 nodes)
    text = graph_sessions()
    text = "\n".join(ln for ln in text.splitlines() if not ("nodes=2048" in ln and "delay_ms=0" in ln))
    st, ev = gc.graph_check(text + "\n")
    assert st == "FAIL"
    assert "graph_2048:0/5" in ev["missing"]
    # a process the budget left no time for
    st, ev = gc.graph_check(
        graph_sessions(drop=(("delay", 2),)).replace(
            "GRAPH_RUN set=delay run=2 rc=0", "GRAPH_RUN set=delay run=2 rc=None not_started(budget)"
        )
    )
    assert "delay2:not_started(rc=None)" in ev["run_failed"]
    assert gc.expected_sessions(5)["graph_256"] == 5
    assert gc.expected_sessions(5)["eager_64"] == 1


def test_feature_matrix_driver(tmp_path):
    from tests.e2e.profiler.fidelity.drivers import feat_matrix as fm

    hw = {"pcs_methods": ["host_trap"], "spm": False, "att": True, "xnack": True, "avail_ok": True}
    assert fm.unsupported(["--pc-sampling-beta-enabled", "--pc-sampling-method", "host_trap"], {}, hw) == ""
    assert fm.unsupported(["--spm-beta-enabled", "--spm", "SQ_WAVES"], {}, hw) == "spm"
    assert fm.unsupported(["--att"], {}, {**hw, "att": False}) == "thread_trace"
    assert fm.unsupported(["--pmc", "SQ_WAVES"], {}, hw) == ""
    out = tmp_path / "out"
    _write_csv(out / "x" / "run_kernel_trace.csv", ["Kernel_Name"], [["k_compute(float*)"], ["void k_graph(int)"]])
    _write_csv(
        out / "x" / "run_counter_collection.csv", ["Dispatch_Id", "Counter_Name"], [[1, "A"], [1, "B"], [2, "A"]]
    )
    s = fm.summarize(out, "EXPECT x\nE1205 00:00:00.0 1 x.cpp:1] boom\nDONE\n")
    assert "kernel_trace.csv:2" in s
    assert "counter_collection.csv:3(dispatches=2)" in s
    assert "kernels[k_compute=1 k_graph=1]" in s
    assert "errors=1" in s
    assert s.endswith("done=True")
    assert sorted(fm.configs("0")) == sorted(_mod("_feat_matrix").CFGS)


def test_sriov_and_cpx_oracles():
    sv = _mod("_case_sriov_guest_features")
    fmx = _mod("_feat_matrix")
    text = (
        "feat kt rc=0 wall_s=1 files[kernel_trace.csv:2160] kernels[k_compute=1100 k_graph=40] errors=0 done=True\n"
        "feat pmc rc=0 wall_s=1 files[results.db:rocpd_pmc_event=0] kernels[k_compute=1100] errors=0 done=True\n"
        "feat att rc=1 wall_s=1 files[] kernels[] errors=1 done=False\n"
        "feat spm_ok skipped=unsupported(spm)\n"
    )
    r = fmx.rows(text)
    assert r["kt"] == (0, "kernel_trace.csv:2160", "k_compute=1100 k_graph=40")
    works, loud, silent, missing = sv.classify(r)
    assert works == ["kt"]
    assert loud == ["att:rc1"]
    assert silent == ["pmc"]
    assert "spm_ok" in missing
    assert sv.verdict_of(works, loud, silent, missing, [], [], ["pmc"])[0] == "INFRA_ERROR"
    assert sv.verdict_of(["kt"], [], [], [], [], [], []) == ("PASS", "")
    assert sv.verdict_of(["kt"], ["att:rc1"], [], [], ["att"], [], [])[1] == "non_zero_exit_without_an_error_message"
    assert sv.verdict_of(["kt"], [], ["pmc"], [], [], ["pmc"], [])[1].endswith("after_a_warning")
    assert sv.verdict_of(["kt"], [], ["pmc"], [], [], [], ["pmc"])[1].endswith("nothing_printed")
    assert sv.verdict_of([], [], [], [], [], [], [])[0] == "INFRA_ERROR"
    assert sv.first_warning("I0 HSA initialized\nW1205 00:00 1 queue_controller.cpp:230] x\nW1205 real warning\n") == (
        "W1205 real warning"
    )
    cx = _mod("_case_cpx_feature_set")
    spx = {"kt": (0, "f", "k_compute=1100"), "pmc": (0, "f", "k_compute=1100")}
    assert cx.compare(spx, dict(spx), {"kt": (0, "g", "k_compute=1100")}) == ([], [], [])
    assert cx.compare(spx, {"kt": (0, "f", "k_compute=1000")}, {"pmc": (1, "f", "")}) == (["kt", "pmc"], ["pmc"], [])
    # a configuration that crashes in SPX and in CPX alike is not a reference: it is reported as failing in SPX
    both = {**spx, "att": (134, "f", "")}
    assert cx.compare(both, dict(both), {}) == ([], [], ["att"])
    # a configuration one run left out (SPM budget) is not compared
    with_spm = {**spx, "spm_ok": (0, "f", "")}
    assert cx.compare(with_spm, dict(spx), {}, {"spm_ok"}) == ([], [], [])


def test_vllm_graph_decode_oracle():
    v = _mod("_case_vllm_graph_decode")
    assert v.qi_paths("0") == ["image", "inline"]
    assert v.qi_paths(None) == ["image"]
    rounds = {"none": [[64, 64, "LOAD requests=64 errors=0"], [64, 192, "LOAD requests=60 errors=4"]]}
    assert v.errors(rounds, "none") == ["none_B64_N192_errors=4"]
    assert v.errors({"k": [[64, 64, ""]]}, "k") == ["k_B64_N64_errors=no_result"]
    res = {
        "kernel": {
            "workers_with_kernels": 8,
            "worst_worker_dev_pct": 0.4,
            "B64_itl_overhead_pct": 3.0,
            "B64_spread_pct": 1.0,
            "B256_itl_overhead_pct": 5.5,
            "B256_spread_pct": 1.0,
        },
        "kernel_inline": {
            "inline_workers_with_kernels": 7,
            "inline_worst_worker_dev_pct": 2.0,
            "inline_B64_itl_overhead_pct": 9.0,
            "B64_spread_pct": 1.0,
            "inline_B256_itl_overhead_pct": 1.0,
            "B256_spread_pct": 1.0,
        },
    }
    assert v.judge_paths(res, 8) == [
        "kernel_inline_records_from_7_of_8_workers",
        "kernel_inline_workers_disagree_on_kernels_per_step",
    ]
    from tests.e2e.profiler import _reference_cost as rc

    assert v.REF_FACTOR == rc.REF_FACTOR  # the area's one reference rule (measured in the same session)
    compile(rc.TORCH_LOOP, "reference_loop", "exec")
    assert "reference_cost.measure(" in (pathlib.Path(v.__file__)).read_text()
    # 2026-12-08 run (MI325X, TP8): B64 11.04 -> 12.0 ms with 1,217 kernels per step, B256 12.93 -> 13.75 ms with 3,711;
    # with a graph-replay reference of 0.8 us per kernel node (measured in the same session) the allowed increase is
    # 2 x 1,217 x 0.8 us = 1.95 ms at B64: it passes; the added cost per node and the tier percentages are reported
    rec = {
        "kernel": {
            "workers_with_kernels": 8,
            "worst_worker_dev_pct": 0.4,
            "B64_kernels_per_step": 1217.0,
            "B64_itl_none_ms": 11.04,
            "B64_itl_kernel_ms": 12.0,
            "B64_spread_pct": 0.0,
            "B256_kernels_per_step": 3711.0,
            "B256_itl_none_ms": 12.93,
            "B256_itl_kernel_ms": 13.75,
            "B256_spread_pct": 0.15,
        }
    }
    over, band, tier = v.judge_itl(rec, {"kernel": 0.8})
    assert (over, band) == ([], [])
    assert [t.split(":")[0] for t in tier] == ["kernel_B64", "kernel_B64", "kernel_B256", "kernel_B256"]
    assert "0.789 us added per kernel node, 0.99x the graph-replay reference 0.8 us" in tier[0]
    r = v.conclude([], rec, "0", {}, {"kernel": 0.8})
    assert r.status == "PASS"
    assert len(r.reported) == 4
    # a cost far above the reference fails; above it only within the unprofiled servers' spread is INCONCLUSIVE
    slow = {"kernel": {**rec["kernel"], "B64_itl_kernel_ms": 30.0}}
    over, band, _ = v.judge_itl(slow, {"kernel": 0.8})
    assert over == ["kernel_B64_itl_+18.96ms_allowed_1.95ms_noise_0.00ms"]
    noisy = {"kernel": {**slow["kernel"], "B64_spread_pct": 160.0}}
    over, band, _ = v.judge_itl(noisy, {"kernel": 0.8})
    assert (over, [b.split("_itl")[0] for b in band]) == ([], ["kernel_B64"])
    assert v.conclude([], noisy, None, {}, {"kernel": 0.8}).status == "INCONCLUSIVE"
    # a path whose graph reference shows no measurable added time is not judged (INCONCLUSIVE, not a 0 allowance)
    r = v.conclude([], rec, None, {}, {}, ["kernel latency (no measurable time)"])
    assert r.status == "INCONCLUSIVE"
    assert "graph=True" in (pathlib.Path(v.__file__)).read_text()
    # no reference for a path: its latency is not judged; record items still are
    assert v.judge_itl(slow, {}) == ([], [], [])
    bad = v.judge_paths(res, 8)
    r = v.conclude(bad, res, "0", {}, {})
    assert r.status == "PASS"
    assert all("ROCPROFILER_QUEUE_INTERPOSITION=0" in x for x in r.reported)
    r = v.conclude(bad, res, None, {}, {})
    assert r.status == "FAIL"
    assert [f.detail for f in r.findings] == bad
    r = v.conclude(["kernel_inline_server_did_not_start"], slow, "0", {}, {"kernel": 0.8})
    assert r.status == "FAIL"
    assert [f.check for f in r.findings] == ["itl_overhead_over_limit"]
    assert r.reported[0].startswith("kernel_inline_server_did_not_start: inline path")


def test_kernel_trace_completeness_reports_timestamp_swaps():
    m = _mod("_case_kernel_trace_completeness")
    assert m.swap_report({"kernel": 0, "sys": 0}) == []
    rep = m.swap_report({"kernel": 1203, "sys": 0, "sys_inline": 7})
    assert rep == [
        "rocprofiler-sdk logged 'start time is after end time ... Swapping' per mode: kernel 1203, sys_inline 7; "
        "those records' durations are the swapped difference (not judged)"
    ]
    assert m.SWAP.search("dispatch times where the start time is after end time. Swapping the values")


def test_sriov_hardware_skipped_configurations_are_not_missing():
    sv = _mod("_case_sriov_guest_features")
    text = "feat pcs_1ms skipped=unsupported(pc_sampling_host_trap)\nfeat spm_ok skipped=unsupported(spm)\n"
    sk = sv.hw_skipped(text + "feat c_pcs_kt skipped=unsupported(pc_sampling_host_trap)\n")
    assert sk == {"pcs_1ms": "pc_sampling_host_trap", "spm_ok": "spm", "c_pcs_kt": "pc_sampling_host_trap"}
    r = {
        c: (
            0,
            "k_compute=1100 HIP_RUNTIME_API HSA_CORE_API MARKER_CORE_RANGE_API KFD_ .att: memory_copies=400 "
            "memory_allocations=1 rocpd_pmc_event=5 rocpd_sample=3",
            "k_compute=1100",
        )
        for c in sv.EXPECT
        if c not in sk
    }
    works, loud, silent, missing = sv.classify(r, sk)
    assert missing == []
    assert sv.verdict_of(works, loud, silent, missing, [], [], [])[0] == "PASS"
    assert sv.classify(r)[3] == sorted(sk, key=list(sv.EXPECT).index)


def _driver(tmp_path, *args: str, timeout: float = 60) -> dict:
    import subprocess
    import sys

    r = subprocess.run(
        [sys.executable, str(SUB / "drivers" / "fidelity_driver.py"), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=tmp_path,
        check=False,
    )
    line = next(x for x in r.stdout.splitlines() if x.startswith("PROFILER_NODE_RESULT "))
    return json.loads(line.split(" ", 1)[1])


def test_fidelity_driver_steps_run_locally(tmp_path):
    import sys

    py = sys.executable
    r = _driver(
        tmp_path,
        "maxrss",
        "--timeout",
        "30",
        "--log",
        str(tmp_path / "m.log"),
        "--",
        py,
        "-c",
        "x = bytearray(64 << 20); print('ns_per_op=1.0')",
    )
    assert r["rc"] == 0
    assert r["maxrss_kb"] > 60 * 1024
    assert "ns_per_op=1.0" in r["output"]
    r = _driver(
        tmp_path,
        "churn",
        "--log",
        str(tmp_path / "c.log"),
        "--neighbour-log",
        str(tmp_path / "n.log"),
        "--neighbour",
        "--",
        py,
        "-c",
        "import time; time.sleep(1); print('main')",
        "::neighbour::",
        "true",
    )
    assert r["rc"] == 0
    assert "main" in r["output"]
    assert r["neighbour_runs"] >= 1
    r = _driver(
        tmp_path,
        "parallel",
        "--log-prefix",
        str(tmp_path / "p"),
        "--gpus",
        "0,1",
        "--",
        py,
        "-c",
        "import os; print('gpu', os.environ['ROCR_VISIBLE_DEVICES'], '{gpu}')",
    )
    assert r["rcs"] == {"0": 0, "1": 0}
    assert "gpu 1 1" in r["outputs"]["1"]
    r = _driver(
        tmp_path, "parallel", "--log-prefix", str(tmp_path / "q"), "--gpus", "0", "--timeout", "2", "--", "sleep", "30"
    )
    assert r["rcs"] == {"0": 124}
    assert r["wall_s"] < 15


def test_rocprof_sys_kfd_categories(tmp_path):
    k = _mod("_case_rocprof_sys_kfd_events")
    db = tmp_path / "rocpd-1-0.db"
    with sqlite3.connect(db) as c:
        c.execute("create table regions(category)")
        rows = ["rocm_hip_api", "rocm_kfd_page_fault", "rocm_kfd_event_page_migrate", "rocm_kfd_queue", "numa"]
        c.executemany("insert into regions values (?)", [(x,) for x in rows])
    counts = fc.kfd_regions(str(tmp_path), list(k.PATTERNS))
    assert k.kfd_records(counts) == 2
    assert "kfd_events" in k.ROCM


class _FakeCtx:
    """Just enough of CaseContext for the missing-component branches (no node, no GPU)."""

    def __init__(self, hw=None, binaries=None, ok=False):
        from types import SimpleNamespace

        self.node = SimpleNamespace(rock_dir="/opt/rocm-x", base_env={})
        self.binaries = dict(binaries or {})
        self._hw, self._ok = dict(hw or {}), ok
        self.rocprofv3 = "/opt/rocm-x/bin/rocprofv3"

    def hw(self):
        return self._hw

    def facts(self):
        return {"euid": 0}

    def sh(self, *_a, **_k):
        from types import SimpleNamespace

        return SimpleNamespace(ok=self._ok, stdout="", exit_code=0 if self._ok else 1)

    def optional_program(self, p):
        return self.binaries.get(p)

    def program_skip_reason(self, p):
        return f"{p} not built: the rocSHMEM demo source is not in this ROCm"

    def missing_optional(self, p):
        from tests.common.profiler.verdict import UNSUPPORTED, Verdict

        return None if p in self.binaries else Verdict(UNSUPPORTED, reason=self.program_skip_reason(p))


def test_missing_tools_follow_the_missing_tool_rule(monkeypatch):
    """rocprof-sys belongs to the ROCm build under test (INFRA_ERROR); mpirun, the trace processor and bpftrace are
    node tools (BLOCKED); the rocSHMEM demo source is in only some ROCm builds (UNSUPPORTED)."""
    from tests.common.profiler.verdict import BLOCKED, INFRA_ERROR, UNSUPPORTED

    k = _mod("_case_kineto_with_rocprof_sys")
    monkeypatch.setattr(k, "torch_preconditions", lambda ctx: None)
    v = k.run(_FakeCtx())
    assert v.status == INFRA_ERROR
    assert "rocprof-sys-run is missing from the ROCm build under test" in v.reason
    v = _mod("_case_rocprof_sys_kfd_events").run(_FakeCtx(hw={"xnack": True}))
    assert v.status == INFRA_ERROR
    assert "rocprof-sys" in v.reason
    r = _mod("_case_rocshmem_trace")
    v = r.run(_FakeCtx())
    assert v.status == UNSUPPORTED
    assert v.reason.startswith("rocshmem-demo not built")
    v = r.run(_FakeCtx(binaries={"rocshmem-demo": "/b/rocshmem-demo"}))
    assert v.status == BLOCKED
    assert "mpirun" in v.reason
    p = _mod("_case_perfetto_buffer_loss")
    monkeypatch.setattr(p, "trace_processor", lambda ctx: "")
    v = p.run(_FakeCtx())
    assert v.status == BLOCKED
    assert "trace processor" in v.reason
    v = _mod("_case_interrupts_per_kernel").run(_FakeCtx())
    assert v.status == BLOCKED
    assert "bpftrace" in v.reason


def test_mandatory_rocprofv3_tool_still_fails(monkeypatch):
    from tests.common.profiler.verdict import INFRA_ERROR

    m = _mod("_case_pc_sample_loss")
    ctx = _FakeCtx(hw={"pcs_methods": ["host_trap"], "avail_ok": True})
    ctx.facts = lambda: {"euid": 0, "rocprofv3_avail": ""}
    assert m.run(ctx).status == INFRA_ERROR


def test_58_spm_mode_takes_the_shared_spm_budget():
    from types import SimpleNamespace

    from tests.common.profiler.verdict import FAIL, INCONCLUSIVE
    from tests.e2e.profiler.fidelity import _case_host_memory_per_mode as hm

    calls = []

    def script(_driver, args, **kw):
        calls.append(kw["label"])
        return "", {"rc": 0, "maxrss_kb": 2048}

    node = SimpleNamespace(spm_budget=lambda *_a: {"ok": False, "count": 12, "max": 12}, python_script=script)
    ctx = SimpleNamespace(
        case=SimpleNamespace(id="rpo_58_host_memory_per_mode"),
        binaries={"feat_app": "/b/feat_app"},
        staged_path=lambda *a: "/s/fidelity_driver.py",
        hw=lambda: {"spm": True, "family": "cdna", "pcs_methods": [], "att": False},
        node=node,
        path=lambda *a: "/w/" + "/".join(a),
        work="/w",
        rocprofv3="rocprofv3",
        log=lambda _m: None,
        rm=lambda *_a: None,
    )
    v = hm.run(ctx)
    assert "spm" not in calls
    # the SPM mode not measured is not a PASS
    assert v.status == INCONCLUSIVE
    assert "SPM session budget of this boot is used (12/12)" in v.reason
    assert v.metrics["host_memory_none_mb"] == 2.0
    # another mode failing decides over the SPM gap
    node.python_script = lambda _d, args, **kw: ("", {"rc": -11 if kw["label"] == "kernel" else 0, "maxrss_kb": 2048})
    v = hm.run(ctx)
    assert v.status == FAIL
    assert [f.where for f in v.findings] == ["kernel"]
    assert "spm mode not run" in v.reported[0]


def test_44_judges_the_run_wrapper_result():
    from tests.common.profiler.verdict import BLOCKED, FAIL, PASS
    from tests.e2e.profiler.fidelity import _case_hang_fault_detection as hf

    stalled = {"rc": 124, "stalled": "no output for 30 s", "timed_out": True, "duration": 31.2}
    # recorded on MI325X: 40 frames of HIP's threads in the record, the main thread last in the file
    text = (
        'Thread 2 (Thread 0x7f (LWP 11) "attach_queues"):\n#0  0x1 in ioctl () from libc.so.6\n'
        'Thread 1 (Thread 0x7f (LWP 10) "attach_queues"):\n'
        "#0  0x00007f9404ae57f8 in __GI___clock_nanosleep (clock_id=clock_id@entry=0, flags=flags@entry=0) at x.c:78\n"
        "#1  0x00007f9404aea677 in __GI___nanosleep (req=req@entry=0x7ffe76a68390, rem=rem@entry=0x0) at y.c:25\n"
        "#3  0x00005edbe4c8385a in test_gate_wait(char const*, char const*, int) ()\n"
    )
    rec = {"pid": 10, "comm": "attach_queues", "note": "", "frames": ["#0  0x1 in ioctl ()"] * 40}
    good = {**rec, "file": "/w/blocked.pid10.stack.txt", "text": text}
    v = hf.judge(stalled, [good], 3)
    assert v.status == PASS
    assert v.evidence["stack_file"] == "/w/blocked.pid10.stack.txt"
    assert v.evidence["main_thread_frames_from"] == "stack file text"
    assert hf.judge(stalled, [{**rec, "file": "f"}], 0).findings[0].check == "no_stack_with_frames"
    # sleep frames in the frame list (any thread) are not enough: the main thread must hold the gate frame
    frames = {**rec, "frames": ["#0  0x7f in __GI___clock_nanosleep () from libc.so.6", "#1  usleep ()"], "file": "f"}
    assert hf.judge(stalled, [frames], 0).findings[0].check == "no_stack_with_frames"
    # the record's main-thread frames (node_helper stacks.record main_frames) are enough without the file
    from tests.common.profiler.node_helper import stacks

    main = {**rec, "file": "f", "main_frames": stacks.main_thread_frames(text, 10)}
    v = hf.judge(stalled, [main], 0)
    assert v.status == PASS
    assert v.evidence["main_thread_frames_from"] == "record"
    # a helper thread asleep in nanosleep while the main thread is blocked inside the profiler: not the waiting program
    other_thread = (
        'Thread 2 (Thread 0x7f (LWP 11) "attach_queues"):\n'
        "#0  0x1 in __GI___clock_nanosleep () from libc.so.6\n"
        "#1  0x2 in test_gate_wait(char const*, char const*, int) ()\n"
        'Thread 1 (Thread 0x7f (LWP 10) "attach_queues"):\n#0  0x3 in pthread_mutex_lock ()\n'
        "#1  0x4 in rocprofiler::tool::finalize() () from librocprofiler-sdk-tool.so\n"
    )
    v = hf.judge(stalled, [{**rec, "file": "f", "text": other_thread}], 0)
    assert [f.check for f in v.findings] == ["no_stack_with_frames"]
    assert "main-thread" in v.findings[0].detail
    # gdb refused or missing: the detection is judged, the stack part is BLOCKED with the reason
    refused = {"pid": 9, "note": "ptrace refused: ptrace: Operation not permitted.", "frames": []}
    v = hf.judge(stalled, [refused], 0)
    assert v.status == BLOCKED
    assert "ptrace refused" in v.reason
    assert hf.judge(stalled, [{"pid": 9, "note": "gdb not installed", "frames": []}], 0).status == BLOCKED
    # stacks that hold no frames of the waiting program, or no stack at all, fail the harness
    other = {"pid": 9, "note": "", "frames": ["#0  0x1 in main ()"], "file": "f"}
    assert [f.check for f in hf.judge(stalled, [other], 0).findings] == ["no_stack_with_frames"]
    assert [f.check for f in hf.judge(stalled, [], 0).findings] == ["no_stack_with_frames"]
    # killed at the wall limit instead of the stall watcher, or no hang at all: the harness failed
    v = hf.judge({"rc": 124, "stalled": "", "timed_out": True, "duration": 600.0}, [], 0)
    assert v.status == FAIL
    assert v.findings[0].check == "stall_not_detected"
    v = hf.judge({"rc": 0, "stalled": "", "timed_out": False, "duration": 120.5}, [], 0)
    assert [f.check for f in v.findings] == ["no_hang_detected"]
    assert v.findings[0].known is None
    v = hf.judge({**stalled, "rc": 137}, [good], 0)
    assert [f.check for f in v.findings] == ["stalled_run_exit_status"]


def test_maxrss_stall_records_stacks_through_the_node_helper(tmp_path, monkeypatch):
    from tests.e2e.profiler.fidelity.drivers import fidelity_driver as fd

    calls = []
    monkeypatch.setattr(
        fd.procs,
        "thread_stacks",
        lambda leader, tree, prefix: calls.append(prefix)
        or [{"pid": leader, "note": "gdb not installed", "frames": []}],
    )
    a = type(
        "A",
        (),
        dict(
            log=str(tmp_path / "m.log"),
            unset=None,
            timeout=30,
            stall=1,
            watch=None,
            need_gb=0,
            poll=0.2,
            cmd=["sleep", "20"],
        ),
    )()
    res = fd.cmd_maxrss(a)
    assert res["killed"] == "stall"
    assert calls == [str(tmp_path / "m")]
    assert res["stack_files"] == 0
    assert res["stacks"][0]["note"] == "gdb not installed"


def _rss(mb: int, **kw) -> dict:
    return {"rc": 0, "maxrss_kb": mb * 1024, "killed": None, "output": "BENCH launch ns_per_op=900.0", **kw}


def _stalled(**kw) -> dict:
    return {"rc": -9, "maxrss_kb": 0, "killed": "stall", "idle_s": 300.4, "wall_s": 345.0, "watched_bytes": 9, **kw}


def test_60_slope_from_the_first_to_the_last_run_and_its_limits():
    from tests.common.profiler.verdict import FAIL, PASS

    r = _mod("_case_rss_growth")
    assert r.CALLS == (1000000, 2000000, 4000000)
    assert r.need_gb() == 38.4
    assert [r.run_limit_s(n) for n in r.CALLS] == [360, 420, 540]
    assert sum(r.run_limit_s(n) + 600 for n in r.CALLS) < 60 * 60
    v = r.judge({1000000: _rss(478), 2000000: _rss(757), 4000000: _rss(1314)}, "gfx942")
    assert v.status == PASS
    assert v.evidence["mb_per_million_calls"] == 279
    assert v.evidence["slope_calls"] == "1000000-4000000"
    assert not v.reported
    v = r.judge({1000000: _rss(478), 2000000: _rss(1757), 4000000: _rss(5000)}, "gfx942")
    assert v.status == FAIL
    assert v.findings[0].check == "host_memory_leak"
    v = r.judge({1000000: _rss(478), 2000000: {"rc": 134, "maxrss_kb": 9, "output": "F1208 abort"}}, "gfx942")
    assert v.status == FAIL
    assert v.findings[0].label() == "calls_2000000:run_did_not_finish"


def test_60_stall_is_reported_on_gfx1151_and_a_failure_elsewhere():
    from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, PASS

    r = _mod("_case_rss_growth")
    runs = {1000000: _rss(478), 2000000: _rss(757), 4000000: _stalled()}
    v = r.judge(runs, "gfx1151")
    assert v.status == PASS
    assert v.evidence["slope_calls"] == "1000000-2000000"
    assert v.evidence["mb_per_million_calls"] == 279
    assert len(v.reported) == 1
    assert v.reported[0].startswith(f"{r.STALL_KEY}: calls_4000000 ")
    assert "(not judged)" in v.reported[0]
    v = r.judge(runs, "gfx950")
    assert v.status == FAIL
    assert v.findings[0].label() == "calls_4000000:run_stalled"
    assert v.findings[0].known is None
    v = r.judge({1000000: _rss(478), 2000000: _stalled(), 4000000: _stalled()}, "gfx1151")
    assert v.status == INCONCLUSIVE
    assert "1 of 3 runs completed" in v.reason
    assert r.STALL_KEY in v.reason
    v = r.judge({1000000: _rss(478), 2000000: _rss(757), 4000000: _rss(1314, killed="timeout", wall_s=540)}, "gfx1151")
    assert v.status == FAIL
    assert v.findings[0].label() == "calls_4000000:run_timed_out"


def test_60_not_enough_disk_is_not_run():
    from tests.common.profiler.verdict import BLOCKED, PASS

    r = _mod("_case_rss_growth")
    nr = {"not_run": "disk", "need_gb": 38.4, "free_gb": 25.0, "disk_path": "/w"}
    v = r.judge({1000000: nr}, "gfx1151")
    assert v.status == BLOCKED
    assert v.reason.startswith("calls_1000000 not run: not enough free disk: needs 38.4 GB free in /w")
    assert "25.0 GB free" in v.reason
    v = r.judge({1000000: _rss(478), 2000000: _rss(757), 4000000: nr}, "gfx942")
    assert v.status == PASS
    assert v.reported
    assert "calls_4000000 not run: not enough free disk" in v.reported[0]


def test_60_driver_kills_a_stalled_group_and_checks_disk(tmp_path):
    import sys

    py = sys.executable
    watched = tmp_path / "trace"
    watched.mkdir()
    # writes for 2 s, then sleeps without output: killed for no progress, with the child it started
    prog = (
        "import subprocess, sys, time\n"
        "c = subprocess.Popen(['sleep', '60'])\n"
        "print('child', c.pid, flush=True)\n"
        f"for i in range(4):\n    open({str(watched / 'x.dat')!r}, 'a').write('y' * 100); time.sleep(0.5)\n"
        "time.sleep(60)\n"
    )
    r = _driver(
        tmp_path,
        "maxrss",
        "--timeout",
        "40",
        "--log",
        str(tmp_path / "s.log"),
        "--stall",
        "3",
        "--watch",
        str(watched),
        "--poll",
        "0.2",
        "--",
        py,
        "-c",
        prog,
    )
    assert r["killed"] == "stall"
    assert r["rc"] == -9
    assert 3 <= r["idle_s"] < 10
    assert r["wall_s"] < 15
    assert r["watched_bytes"] == 400
    child = int(re.search(r"child (\d+)", r["output"]).group(1))
    assert not pathlib.Path(f"/proc/{child}").exists() or "Z" in pathlib.Path(f"/proc/{child}/stat").read_text()
    r = _driver(
        tmp_path, "maxrss", "--timeout", "2", "--log", str(tmp_path / "t.log"), "--poll", "0.2", "--", "sleep", "30"
    )
    assert r["killed"] == "timeout"
    r = _driver(
        tmp_path, "maxrss", "--timeout", "30", "--log", str(tmp_path / "d.log"), "--need-gb", "1e9", "--", "true"
    )
    assert r["not_run"] == "disk"
    assert r["need_gb"] == 1e9
    assert r["free_gb"] < 1e9
    assert r["disk_path"] == str(tmp_path)
    assert not (tmp_path / "d.log").exists()


def test_sriov_guest_check_does_not_take_a_container_for_a_vm(monkeypatch):
    from types import SimpleNamespace

    from tests.common.profiler.verdict import UNSUPPORTED

    sv = _mod("_case_sriov_guest_features")

    class Ctx:
        def __init__(self, detect, flag):
            self.detect, self.flag, self.cmds = detect, flag, []

        def sh(self, cmd, *_a, **_k):
            self.cmds.append(cmd)
            if "systemd-detect-virt" in cmd:
                return SimpleNamespace(ok=True, stdout=self.detect + "\n")
            return SimpleNamespace(ok=self.flag, stdout="")

    assert sv.vm_guest(Ctx("none", True)) == "none"
    c = Ctx("kvm", False)
    assert sv.vm_guest(c) == "kvm"
    assert "systemd-detect-virt --vm" in c.cmds[0]
    assert sv.vm_guest(Ctx("no_tool", True)) == "hypervisor_cpu_flag"
    assert sv.vm_guest(Ctx("no_tool", False)) == "none"
    assert sv.vm_guest(Ctx("", False)) == "none"
    monkeypatch.delenv(sv.FORCE_ENV, raising=False)
    v = sv.run(Ctx("none", False))
    assert v.status == UNSUPPORTED
    assert v.reason.startswith("not a virtual machine guest")


def test_rocshmem_trace_takes_the_rocshmem_launcher(monkeypatch):
    from tests.common.profiler.verdict import BLOCKED

    r = _mod("_case_rocshmem_trace")
    monkeypatch.setenv("ROCM_TEST_PROFILER_ROCSHMEM_MPIRUN", "/opt/ompi4/bin/mpirun")
    ctx = _FakeCtx(binaries={"rocshmem-demo": "/b/rocshmem-demo"})
    seen = []
    ctx.sh = lambda cmd, *a, **k: seen.append(cmd) or type("R", (), {"ok": False, "stdout": ""})()
    v = r.run(ctx)
    assert v.status == BLOCKED
    assert v.reason == (
        "node tool mpirun (MPI) is not available: not installed on the node (ROCM_TEST_PROFILER_ROCSHMEM_MPIRUN: "
        "/opt/ompi4/bin/mpirun)"
    )
    assert seen == ["command -v /opt/ompi4/bin/mpirun"]


def test_vllm_decode_driver_looks_up_the_model_in_the_given_hub(tmp_path, monkeypatch):
    """The hub directory goes to snapshot_download as cache_dir: huggingface_hub reads HF_HUB_CACHE when it is imported,
    so setting the variable afterwards looked in the default cache (80 skipped as 'model not cached')."""
    import sys
    import types

    seen = {}

    def fake(model, local_files_only, cache_dir=None, revision=None):
        seen.update(model=model, offline=local_files_only, cache_dir=cache_dir, revision=revision)
        return str(tmp_path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=fake))
    monkeypatch.syspath_prepend(str(SUB / "drivers"))
    monkeypatch.setenv("ROCM_TEST_PROFILER_NODE_HELPER", str(SUB.parents[2] / "common" / "profiler" / "node_helper"))
    drv = importlib.import_module("vllm_decode_driver")
    a = types.SimpleNamespace(model="m/x", hub="/hub", revision="0" * 40)
    assert drv.cmd_cached(a) == {"cached": True, "hub": "/hub"}
    assert seen == {"model": "m/x", "offline": True, "cache_dir": "/hub", "revision": "0" * 40}

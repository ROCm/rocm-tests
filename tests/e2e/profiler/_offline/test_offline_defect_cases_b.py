# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the exit-status, time-out and known-tag oracles of cases 301, 305, 306, 309 and 351, and of the
counter-session driver's process-tree kill. No GPU required."""

from __future__ import annotations

import importlib
import pathlib
import sys

import pytest

from tests.common.profiler.verdict import INCONCLUSIVE, PASS, Verdict
from tests.e2e.profiler import (
    _case_att_target_cu as att305,
    _case_concurrent_counter_sessions as ccs,
    _case_module_unload_wait as unload,
    _case_pmc_perfetto_scaling as pfs,
    _case_spm_interval_output as spm,
)

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

FAST = "RESULT ok=1 unload_ms=12.5 kernel_saw_flag=1 kernel_timed_out=0"
MISSED = "RESULT ok=0 unload_ms=10003.2 kernel_saw_flag=0 kernel_timed_out=1"


def _src_module(name: str):
    src = str(pathlib.Path(__file__).resolve().parents[1] / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    return importlib.import_module(name)


# ------------------------------------------------------------------ 351


def test_351_exit_status_after_the_result_line():
    assert unload.judge_mode("kernel", [FAST, FAST], [0, 0])[2] == []
    assert unload.judge_mode("sys", [FAST, FAST], [0, -11])[2] == [("sys_exit_139_after_result_in_1_runs", None)]
    assert unload.judge_mode("sys", [FAST], [124])[2] == [("sys_hung_after_result_in_1_runs", None)]
    # exit 1 is right when the flag was missed, wrong when it was seen
    assert ("sys_flag_missed", None) in unload.judge_mode("sys", [MISSED], [1])[2]
    assert not any("exit" in c for c, _ in unload.judge_mode("sys", [MISSED], [1])[2])
    assert unload.judge_mode("sys", [FAST], [1])[2] == [("sys_exit_1_after_result_in_1_runs", None)]
    assert unload.judge_mode("kernel", [FAST, FAST])[2] == []  # without exit statuses (older callers)


# ------------------------------------------------------------------ 305


def test_305_absent_target_cu_run_is_judged():
    assert att305.absent_check(0, "silent_empty") is None
    assert att305.absent_check(0, "traced") is None
    assert att305.absent_check(1, "reported") is None  # refused with a message
    assert att305.absent_check(134, "silent_empty")[0] == "absent_cu_aborts"
    assert att305.absent_check(139, "reported")[0] == "absent_cu_aborts"
    assert att305.absent_check(124, "silent_empty")[0] == "absent_cu_hung"
    assert att305.absent_check(1, "silent_empty")[0] == "absent_cu_failed_without_message"


# ------------------------------------------------------------------ 309


def test_309_time_outs_and_runs_without_output_are_new():
    words = "interval|usage|required"
    assert spm.judge_bounds("no_interval", 124, "W ... spm interval ...", 0, 0, words, "spm_options") == [
        ("no_interval_hung", "")
    ]
    assert spm.judge_bounds("interval_65536", 0, "", 0, 0, "interval|range", "spm_interval_range") == [
        ("interval_65536_rc0_no_spm_output(files0,spm_rows0)", "")
    ]
    assert spm.judge_bounds("no_interval", 0, "", 2, 9000, words, "spm_options") == []
    assert spm.judge_counter("grbm", 124, "GRBM_GUI_ACTIVE is not supported", 0, 0, "0") == [("grbm_hung", "")]


def test_309_grbm_runs_mark_spm_options_only_where_grbm_is_not_spm_capable():
    v = spm.marks(Verdict.from_findings([]), ["grbm", "sq_waves", "grbm_sq_waves"], "gfx942", "1")
    assert "spm_options" not in (v.checked or set())
    assert "spm_options" in v.not_applicable
    v = spm.marks(Verdict.from_findings([]), ["grbm", "sq_waves"], "gfx942", "0")
    assert "spm_options" in v.checked
    v = spm.marks(Verdict.from_findings([]), ["no_interval", "grbm"], "gfx942", "1")
    assert "spm_options" in v.checked  # no_interval checks it anyway
    assert "spm_options" not in v.not_applicable


# ------------------------------------------------------------------ 306


def test_306_failed_convert_and_query_are_not_the_known_defect():
    # a failed N = 250 convert empties the converted points: every dispatch differs there, which is not the defect
    assert pfs.per_dispatch_items("convert", {"convert"}) == []
    assert pfs.per_dispatch_items("direct,convert", {"convert"}) == ["per_dispatch_values_differ_in(direct)"]
    assert pfs.known_of("per_dispatch_values_differ_in(direct)") == "perfetto_counter_scaling"
    assert pfs.per_dispatch_items("-", set()) == []
    assert pfs.per_dispatch_items("unparsed", set()) == ["per_dispatch_values_differ_in(unparsed)"]
    assert pfs.known_of("per_dispatch_convert_failed(rc1,pftrace=no)") is None
    assert pfs.tp_failure("TPQ_FAILED exit 1: boom") == "exit 1: boom"
    assert pfs.tp_failure("12") == ""
    v = pfs.finish([], [], {}, ["run.pftrace (no result within 600 s)"])
    assert v.status == INCONCLUSIVE
    assert pfs.finish([], [], {}, []).status == PASS
    v = pfs.finish(["per_dispatch_convert_failed(rc1,pftrace=no)"], [], {}, ["x (y)"])
    assert v.findings[0].known is None


def test_306_csv_reference_is_checked():
    assert pfs.csv_reference_check("rows=250 values=1:250", 250, 64) is None
    assert pfs.csv_reference_check("rows=250 values=2:250", 250, 32) is None
    assert pfs.csv_reference_check("rows=250 values=2:250", 250, None) is None
    assert pfs.csv_reference_check("rows=248 values=1:248", 250, 64).startswith("per_dispatch_csv_reference_wrong")
    assert pfs.csv_reference_check("rows=250 values=0:3,1:247", 250, 64).startswith("per_dispatch_csv_reference")
    assert pfs.csv_reference_check("", 250, 64).startswith("per_dispatch_csv_reference_unreadable")


def test_306_csv_reference_reader(tmp_path):
    drv = _src_module("check_counter_rows")
    f = tmp_path / "counter_collection.csv"
    f.write_text(
        "Dispatch_Id,Kernel_Name,Counter_Name,Counter_Value\n"
        "1,__amd_rocclr_fillBufferAligned,SQ_WAVES,4\n2,add_one(float*),SQ_WAVES,1\n3,add_one(float*),SQ_WAVES,1\n"
    )
    assert drv.csv_reference(str(f), "add_one") == (2, {1.0: 2})


def test_306_tpq_reports_failures(tmp_path):
    tools = _src_module("profile_tools")
    out = tools.tpq(str(tmp_path / "no_such_trace_processor"), "t.pftrace", "select 1;")
    assert out.startswith(tools.TPQ_FAILED)
    res = tmp_path / "points.csv"
    assert tools.tpq(str(tmp_path / "no_such_trace_processor"), "t", "q", str(res)).startswith(tools.TPQ_FAILED)
    assert res.read_text() == ""


# ------------------------------------------------------------------ 301

OK = dict(total=4000 * 1216, exact=4000, ru=0, rd=0)


def test_301_failed_processes_are_new_and_untag_the_order():
    w = 1216
    assert ccs.order_findings("pmc1", 1, OK, w) == []
    # user 2 crashed: a new finding, and its low exact count is not the known defect
    fs = ccs.order_findings("pmc2", 1, dict(OK, total=8000 * w, exact2=0, ru2=1), w)
    assert [(f.check, f.known) for f in fs] == [("user2_rc_1", None), ("user2_exact_0", None)]
    # the device session hung (killed at the limit): new, and the missing total is not the known defect
    fs = ccs.order_findings("pmc1", 1, dict(OK, total=None, rd=124), w)
    assert [(f.check, f.known) for f in fs] == [("session_rc_124", None), ("session_total_None", None)]
    # no process failed: the known defect
    fs = ccs.order_findings("pmc1", 1, dict(OK, total=1216, exact=12), w)
    assert {f.known for f in fs} == {"concurrent_counter_sessions"}
    fs = ccs.order_findings("two_sessions", 1, dict(OK, total2=4000 * w, rd2=-9), w)
    assert [f.check for f in fs] == ["session2_rc_-9"]


def test_301_unprofiled_user_failure_is_infra():
    assert ccs.unprofiled_failure("plain1", dict(ru=0)) == ""
    assert "ru=139" in ccs.unprofiled_failure("plain1", dict(ru=139))
    assert "ru2=1" in ccs.unprofiled_failure("plain2", dict(ru=0, ru2=1))
    assert "ru=124" in ccs.unprofiled_failure("two_sessions", dict(ru=124))
    assert ccs.unprofiled_failure("pmc1", dict(ru=1)) == ""  # a --pmc user is profiled: a finding instead


def test_301_driver_kills_through_the_process_tree():
    drv = _src_module("counter_sessions_driver")
    import inspect

    src = inspect.getsource(drv.kill_group)
    assert "ProcessTree" in src
    assert "SIGTERM" in src
    assert "SIGKILL" in src


# ------------------------------------------------------- 309 SPM data, 306 without a trace processor, 352 exits


def test_309_spm_output_needs_sample_rows_not_just_a_database():
    """The rocpd database alone is larger than 4 KB: SPM output means SPM sample rows (spm_counters, pmc events)."""
    assert spm.spm_samples("dispatches=0 with_spm=0 kernels=0 first_launch_only=0 spm_rows=0 pmc_events=0") == 0
    assert spm.spm_samples("dispatches=0 with_spm=0 kernels=0 first_launch_only=0 spm_rows=0 pmc_events=812") == 812
    assert spm.spm_samples("no_db") == 0
    assert spm.spm_samples("dispatches=2 with_spm=2 kernels=1 first_launch_only=0 spm_rows=-1 pmc_events=-1") == 0
    # a 433 MB database without a sample row is not SPM data
    assert spm.judge_counter("sq_waves", 0, "", 1, 0, "1") == [("sq_waves_rc0_files1_spm_rows0", "")]
    assert spm.judge_counter("sq_waves", 0, "", 1, 5, "1") == []
    assert spm.judge_bounds("no_interval", 0, "", 1, 0, "interval", "spm_options") == [
        ("no_interval_rc0_no_spm_output(files1,spm_rows0)", "")
    ]


def test_309_spm_dispatches_counts_every_sample_row(tmp_path):
    import sqlite3

    pt = _src_module("profile_tools")
    db = tmp_path / "x_results.db"
    c = sqlite3.connect(db)
    c.executescript(
        "CREATE TABLE kernels(name TEXT, dispatch_id INT);"
        "CREATE TABLE spm_counters(dispatch_id INT);"
        "CREATE TABLE rocpd_pmc_event(id INT);"
        "INSERT INTO rocpd_pmc_event VALUES (1),(2),(3);"
    )
    c.commit()
    c.close()
    out = pt.spm_dispatches(str(tmp_path))
    assert out.endswith("spm_rows=0 pmc_events=3")
    assert spm.spm_samples(out) == 3


def test_306_without_a_trace_processor_is_never_pass():
    v = pfs.finish([], [], {}, [], tp_missing="ROCM_TEST_PROFILER_TRACE_PROCESSOR not set")
    assert v.status == INCONCLUSIVE
    assert "no trace processor" in v.reason
    assert pfs.finish([], [], {}, []).status == PASS
    # findings of the checks that ran without a trace processor still fail
    assert pfs.finish(["per_dispatch_values_differ_in(rocpd)"], [], {}, [], tp_missing="x").status == "FAIL"


def test_306_runs_the_csv_and_rocpd_checks_without_a_trace_processor():
    src = pathlib.Path(pfs.__file__).read_text()
    assert "not_checked(needs a trace processor and rocpd)" not in src
    assert 'invalid |= {"direct", "convert"}' in src
    assert 'missing_tool("rocpd", rock=True' in src


def test_352_exit_status_after_result_and_before_step():
    from tests.e2e.profiler import _case_fork_during_signal_flush as ffl

    res = "RESULT forks=400 stuck=0 handler_ran=1 fork_errors=0"
    ok = dict(left=0, kfd=0, fork_step_ok=True, rc=143, result="")
    crash_after = dict(left=0, kfd=0, fork_step_ok=True, rc=139, result=res)
    crash_before = dict(left=0, kfd=0, fork_step_ok=False, rc=139, result="")
    assert ffl.exit_bad(dict(ok, rc=0, result=res)) == ""
    assert ffl.exit_bad(dict(ok, rc=143, result=res)) == ""  # the re-sent SIGTERM after RESULT
    assert ffl.exit_bad(ok) == ""
    v = ffl.conclude_runs(0, [], [ok, ok], [ok, crash_after], 2)
    assert v.status == "FAIL"
    assert [(f.where, f.check) for f in v.findings] == [("kernel_trace_2", "run_failed")]
    assert "rc 139 after RESULT" in v.findings[0].detail
    v = ffl.conclude_runs(0, [], [ok, ok], [crash_before], 1)
    assert v.status == "FAIL"
    assert "before the fork step" in v.findings[0].detail
    # a control that crashes is a finding too
    v = ffl.conclude_runs(0, [], [crash_before, ok], [ok], 1)
    assert [(f.where, f.check) for f in v.findings] == [("no_handlers_1", "run_failed")]

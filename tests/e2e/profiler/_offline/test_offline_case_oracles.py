# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the profiler cases' oracles (tests/e2e/profiler/_case_*.py): which run results count as which
finding, and which findings are the known defects. No GPU required."""

from __future__ import annotations

import dataclasses
import importlib
from types import SimpleNamespace

import pytest

from tests.common.profiler.node import RunResult
from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler import (
    _case_att_buffer_full as att,
    _case_attach_getenv_thread as getenv,
    _case_attach_new_queues as queues,
    _case_attach_sync_output_exit as sync_exit,
    _case_avail_sq_waves_description as sqw,
    _case_fork_child_buffer_file as fork,
    _case_kineto_suspend_clock_gap as gap,
    _case_proton_late_import_exit as pexit,
    _case_proton_late_import_trace as ptrace,
    _case_roc_global_cu_mask as cumask,
    _case_thread_launch_selected_regions as regions,
    _case_tmp_dir_unwritable as tmpdir,
)
from tests.e2e.profiler._constants import CASES, KNOWN_DEFECTS
from tests.e2e.profiler._runner import expected_known, known_key_problems, module_strings, not_started_verdict
from tests.e2e.profiler._torch_env import stack_mismatch

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]


def test_case_table_is_consistent():
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids))
    assert all(c.ci in ("nightly", "weekly") and c.runtime in ("fast", "medium", "soak") for c in CASES)
    assert all(not (c.ci == "nightly" and (c.root or c.risky)) for c in CASES)


def test_known_defect_texts_are_public():
    import re

    for text in KNOWN_DEFECTS.values():
        assert not re.search(r"[A-Z]{2,}-[0-9]+|\bF[0-9]{2,3}\b", text), text


# ------------------------------------------------------------------ 364


REF = dict(rc=0, app_ran=True, kernels=2403, txt="")


def _tmp_names(r, tmp="/x/.rocprofv3"):
    return [c for c, _ in tmpdir.judge(dict(dict(app_ran=True, kernels=None, txt="", msg=""), **r), REF, tmp)]


def test_364_judge():
    assert _tmp_names(dict(rc=0, kernels=2403)) == []
    assert _tmp_names(dict(rc=134, kernels=0, txt="F ring_buffer.cpp:106] mmap failed with errno 22", msg="mmap")) == [
        "app_aborted_at_exit",
        "records_lost",
        "message_misleading",
    ]
    assert _tmp_names(dict(rc=134, kernels=0, txt="Permission denied: '/x/.rocprofv3'"), "/x") == [
        "app_aborted_at_exit",
        "records_lost",
    ]
    assert _tmp_names(dict(rc=1, app_ran=False, kernels=0, txt="cannot write temporary files to /x/.rocprofv3")) == []
    assert _tmp_names(dict(rc=124, kernels=0)) == ["hang"]
    r = tmpdir.run_result(
        134, "[rocprofv3] '/b/interaction_probe event_chain' :: 1.0 sec\nmmap failed with errno 22", [], 0
    )
    assert r["app_ran"]
    assert r["msg"].startswith("mmap failed")


def test_364_known_mapping():
    assert tmpdir.known_key("tmp_unwritable", "records_lost") == "tmpdir_unwritable"
    assert tmpdir.known_key("doctor_tmp_unwritable", "doctor_misses_abort") == "doctor_tmpdir"
    assert tmpdir.known_key("tmpdir_env", "records_lost") is None  # the workaround must work
    assert tmpdir.known_key("cwd_unwritable", "hang") is None
    assert tmpdir.doctor_failures(0, "[ FAIL ] filesystem.tmp_writable\nfilesystem.x ok") == ["filesystem.tmp_writable"]
    assert tmpdir.doctor_failures(124, "filesystem.") is None


# ------------------------------------------------------------------ 365


def _reg_names(name, **r):
    base = dict(rc=0, launches=100, diff=0, kernels=0, api_errors=0, first_error="-", hang_at="")
    return [c for c, _ in regions.checks(name, dict(base, **r))]


def test_365_checks():
    assert _reg_names("kt_sel_toggle", kernels=50) == []
    assert _reg_names("kt_sel_toggle", diff=3, rc=1) == ["lost_launches"]
    assert _reg_names("kt_sel_notoggle", kernels=40) == ["records_without_region"]
    assert _reg_names("kt_toggle", kernels=90) == ["records_incomplete"]
    assert _reg_names("kt_sel_toggle", rc=124, diff=None) == ["hang"]
    assert _reg_names("none_toggle", rc=-11, diff=None, kernels=None) == ["crash"]
    assert _reg_names("kt_sel_toggle", diff=3, rc=2, api_errors=1) == ["api_error"]
    p = regions.parse(
        0, "CASE launches=100 counted=97 diff=3 launch_errors=0 sync_errors=0 roctx_errors=0 first_error=-", 5
    )
    assert p["diff"] == 3
    assert p["api_errors"] == 0


def test_365_known_only_for_the_toggling_configs():
    tally = {
        ("kt_sel_toggle", "lost_launches"): ["x"],
        ("kt_marker_toggle", "hang"): ["y"],
        ("sys_sel_toggle", "lost_launches"): ["z"],
        ("kt_sel_toggle", "api_error"): ["w"],
    }
    keys = {(f.where, f.check): f.known for f in regions.tally_findings(tally, 4)}
    assert keys[("kt_sel_toggle", "lost_launches")] == "selected_regions_other_thread"
    assert keys[("kt_marker_toggle", "hang")] == "selected_regions_other_thread"
    assert keys[("sys_sel_toggle", "lost_launches")] is None
    assert keys[("kt_sel_toggle", "api_error")] is None


# ------------------------------------------------------------------ 366


def _attach_r(**kw):
    r = dict(
        attach_status=0,
        attach_msg="",
        detach_ok=True,
        rc=0,
        txt="CASE stream_after ok=1 launched=50\n",
        kernels={"k_count": 50},
    )
    r.update(kw)
    return r


def test_366_checks_and_known():
    assert queues.checks(_attach_r()) == []
    ((c, d),) = queues.checks(_attach_r(kernels={}, no_output_folder=True))
    assert c == "records_missing"
    assert "no output folder" in d
    assert queues.known_key("stream_after", c) == "attach_new_queue"
    assert queues.known_key("stream_after_qi0", c) is None  # a control
    assert queues.known_key("stream_before", c) is None
    assert [c for c, _ in queues.checks(_attach_r(attach_status=-1))] == ["attach_failed"]


# ------------------------------------------------------------------ 370


def test_370_records_and_checks():
    scan = {
        "subdirs": ["100", "101"],
        "csv_lines": {"100/run_hip_api_trace.csv": 84096, "101/run_hip_api_trace.csv": 4096},
    }
    txt = "PARENT parent_pid=100 child=exit ok=1\n"
    r = fork.result("compiler_csv_exit", 0, txt, scan)
    assert (r["parent"], r["child"]) == (84096, 4096)
    assert [c for c, _ in fork.checks("compiler_csv_exit", r)] == ["child_repeats_parent_records"]
    r = fork.result(
        "compiler_csv_exit",
        134,
        txt + "E ring_buffer.cpp:106] mmap failed with errno 22\n",
        {"subdirs": ["100"], "csv_lines": {}},
    )
    assert [c for c, _ in fork.checks("compiler_csv_exit", r)] == ["parent_aborted", "parent_records_lost"]
    db = {"subdirs": ["7"], "rocpd": {"7/a.db": {"regions": 84100}}}
    assert fork.result("compiler_rocpd_exit", 0, "PARENT parent_pid=7 ok=1", db)["parent"] == 84100
    bad = {"subdirs": ["7"], "rocpd": {"7/a.db": {"regions": "error: locked"}}}
    assert fork.result("compiler_rocpd_exit", 0, "PARENT parent_pid=7 ok=1", bad)["parent"] == -1
    assert fork.checks("kernel_csv_exit", fork.result("kernel_csv_exit", 0, "PARENT ok=1", None)) == []


def _stack(pid, child=True, fork_handler=False, note=""):
    return {
        "pid": pid,
        "child": child,
        "fork_handler": fork_handler,
        "note": note,
        "file": f"/o/run.child{pid}.stack.txt",
    }


def test_370_hang_is_the_fork_handler_deadlock_only_with_that_stack():
    # a hang as on a CI runner without gdb: the child reached the profiler's exit, then nothing for 240 s
    def hang(*recs):
        r = fork.result("compiler_csv_exit", 124, "", None, recs)
        ((check, detail),) = fork.checks("compiler_csv_exit", r)
        return check, detail, fork.known_key("compiler_csv_exit", check, r)

    check, detail, known = hang(_stack(7, child=False, note="gdb not installed"), _stack(8, note="gdb not installed"))
    assert (check, known) == ("hang", None)
    assert detail == "no exit within 240 s (stack not captured: gdb not installed)"
    _, detail, known = hang(_stack(7, child=False), _stack(8, fork_handler=True))
    assert known == "fork_handler_deadlock"
    assert "child 8 is in rocprofiler-sdk's fork handler" in detail
    _, detail, known = hang(_stack(7, child=False, fork_handler=True), _stack(8))  # only the child's stack counts
    assert known is None
    assert "child stack not in rocprofiler-sdk's fork handler" in detail
    assert hang()[2] is None
    r = fork.result("sys_csv_exit", 134, "E ring_buffer.cpp:106] mmap failed\n", {"subdirs": [], "csv_lines": {}})
    assert fork.known_key("sys_csv_exit", "parent_aborted", r) == "fork_child_buffer"


def _fork_keys(name, rc, txt, scan=None):
    r = fork.result(name, rc, "PARENT parent_pid=100 ok=1\n" + txt, scan or {"subdirs": ["100"], "csv_lines": {}})
    return [(c, fork.known_key(name, c, r)) for c, _ in fork.checks(name, r)]


def test_370_known_only_in_trigger_runs_with_the_mmap_abort_line():
    mmap = "E ring_buffer.cpp:106] mmap failed with errno 22\n"
    both = [("parent_aborted", "fork_child_buffer"), ("parent_records_lost", "fork_child_buffer")]
    for name in sorted(fork.TRIGGERS):
        assert _fork_keys(name, 134, mmap) == both, name
    # a control that fails is the regression the control exists to catch
    for name in ("compiler_csv__exit", "compiler_csv_exec", "compiler_csv_few"):
        assert _fork_keys(name, -6, mmap) == [("parent_aborted", None), ("parent_records_lost", None)], name
        assert _fork_keys(name, 0, "") == [("parent_records_lost", None)], name
    assert _fork_keys("kernel_csv_exit", 134, mmap) == [("parent_aborted", None)]
    # an abort without the ring_buffer line (another CHECK, std::terminate) in a trigger run is new
    keys = _fork_keys("compiler_csv_exit", 134, "terminate called after throwing an instance of 'std::out_of_range'\n")
    assert keys == [("parent_aborted", None), ("parent_records_lost", None)]
    r = fork.result("compiler_csv_exit", 134, "", {"subdirs": [], "csv_lines": {}})
    assert "without the ring_buffer mmap abort line" in fork.checks("compiler_csv_exit", r)[0][1]


class _ForkCtx:
    """Just enough of CaseContext for the 370 case: every run returns *rc* and *txt* (the no-profiler run passes)."""

    def __init__(self, rc, txt, timed_out=False):
        self.binaries = {"fork_child_exit": "/b/fork_child_exit"}
        self.rocprofv3 = "/r/bin/rocprofv3"
        self.rc, self.txt, self.timed_out = rc, txt, timed_out

    def path(self, name):
        return f"/w/{name}"

    def log(self, _msg):
        pass

    def run(self, argv, label, **_kw):
        if label == "none":
            return RunResult(rc=0, output="PARENT parent_pid=1 ok=1\n", timed_out=False, duration=1.0)
        return RunResult(rc=self.rc, output=self.txt, timed_out=self.timed_out, duration=1.0, scan={"subdirs": []})


def test_370_marks_its_known_keys():
    v = fork.run(_ForkCtx(134, "PARENT parent_pid=9 ok=1\nE ring_buffer.cpp:106] mmap failed with errno 22\n"))
    assert v.checked == {"fork_child_buffer", "fork_handler_deadlock", "signal_pool_release_crash"}
    assert {f.known for f in v.findings if f.where in fork.TRIGGERS} == {"fork_child_buffer"}
    assert {f.known for f in v.findings if f.where not in fork.TRIGGERS} == {None}
    v = fork.run(_ForkCtx(124, "", timed_out=True))  # every run hung: the buffer check never ran
    assert v.checked == {"fork_handler_deadlock", "signal_pool_release_crash"}


# ------------------------------------------------------------------ 371


def test_371_glibc_gating():
    crash = dict(rc=-11, attach_status=-1, attach_msg="", detach_ok=None, txt="GATE pid=5\n", kernels={})
    ((c, _),) = getenv.attach_checks(crash)
    assert c == "target_crashed_during_attach"
    assert getenv.known_key((2, 39), "getenv_attach", c, -11) == "attach_getenv_crash"
    assert getenv.known_key((2, 39), "getenv_attach", c, 139) == "attach_getenv_crash"
    assert getenv.known_key((2, 43), "getenv_attach", c, -11) is None  # a crash on newer glibc is new
    assert getenv.known_key((2, 39), "none_attach", c, -11) is None
    for rc in (134, -6, 135, -7):  # SIGABRT (an SDK CHECK, std::terminate) or SIGBUS is not the getenv SIGSEGV
        ((c2, _),) = getenv.attach_checks(dict(crash, rc=rc))
        assert c2 == "target_crashed_during_attach"
        assert getenv.known_key((2, 39), "getenv_attach", c2, rc) is None
    ok = dict(
        rc=0, attach_status=0, attach_msg="", detach_ok=True, txt="RESULT ok=1 counted=10\n", kernels={"k_count": 10}
    )
    assert getenv.attach_checks(ok) == []


# ------------------------------------------------------------------ 372


def test_372_checks():
    full = att.result(0, "DONE ok=1", {"att_sizes": [16 << 20 // 32] * 32, "att_waves": [100, 60]}, 16 << 20)
    ((c, _),) = att.checks("all_se_16mb", full)
    assert c == "buffer_full_not_reported"
    reported = att.result(0, "DONE ok=1 buffer is full", {"att_sizes": [1], "att_waves": [100, 60]}, 16 << 20)
    assert att.checks("all_se_16mb", reported) == []
    assert [c for c, _ in att.checks("all_se_small", att.result(134, "", {}, 2 << 20))] == ["application_aborted"]
    assert att.checks("all_se_small", att.result(1, "invalid att buffer size", {}, 2 << 20)) == []
    ctrl = att.result(0, "DONE ok=1", {"att_sizes": [1000], "att_waves": [100, 100]}, 384 << 20)
    assert att.checks("one_se_default", ctrl) == []
    assert att.known_key("all_se_small", "application_aborted", -6) == "att_small_buffer_abort"
    assert att.known_key("all_se_small", "application_aborted", 139) is None  # a segfault is not the abort
    assert att.known_key("all_se_16mb", "buffer_full_not_reported", 0) == "att_buffer_full_silent"
    assert att.known_key("one_se_default", "application_aborted", 134) is None


# ------------------------------------------------------------------ 373 / 374


def test_373_counts_and_known():
    names = {"k_before": 20, "k_imported.kd": 20, "k_session": 20, "k_after": 20, "Cijk_Ailk": 21, "other": 3}
    assert ptrace.phase_counts(names) == {"k_before": 20, "k_imported": 20, "k_session": 20, "k_after": 20, "gemm": 21}
    line = (
        "PHASES import=late backend=default tprof=0 expected=20 pcs_env_before=unset pcs_env_after=ON proton: "
        "k_before=0 k_imported=0 k_session=0 k_after=0 gemm=0 kernel_nodes=5 | ok=1"
    )
    lost = {"k_before": 20, "k_imported": 0, "k_session": 0, "k_after": 0, "gemm": 1}
    r = ptrace.parse(134, line, lost)
    assert r["pcs_env"] == "unset->ON"
    checks = [c for c, _ in ptrace.checks("rv3_late", r)]
    assert checks == ["rocprofv3_records_lost", "proton_no_data", "exit_failed"]  # rc 134 after the PHASES line
    assert ptrace.known_key("rv3_late", "exit_failed", r, 0.0) is None  # no std::out_of_range line: new
    assert ptrace.known_key("rv3_late", "rocprofv3_records_lost", r, 0.0) == "proton_late_rocprofv3"
    r_empty = ptrace.parse(0, line, dict(lost, k_before=0))
    assert ptrace.known_key("rv3_late", "rocprofv3_records_lost", r_empty, 0.0) is None  # an empty trace is other
    assert ptrace.known_key("late_tprof", "torch_profiler_no_kernels", r, 5.0) == "kineto_clock_gap"
    assert ptrace.known_key("rv3_late_pcs_off", "rocprofv3_records_lost", r, 0.0) is None  # a control


def test_374_checks():
    r = pexit.parse(
        "torch_after", 134, "DONE variant=torch_after kernels_ok=1\nwhat():  unordered_map::at\nstd::out_of_range"
    )
    assert [c for c, _ in pexit.checks("torch_after", r)] == ["abort_at_exit"]
    assert [c for c, _ in pexit.checks("triton_only", r)] == ["exit_failed"]  # a control that aborts is new
    r = pexit.parse("preload_torch_after", 0, "DONE variant=torch_after preload=0 kernels_ok=1")
    assert [c for c, _ in pexit.checks("preload_torch_after", r)] == ["workload_ignored_variant"]
    assert pexit.supported("preload_other_op", "OTHER_OP")
    assert not pexit.supported("preload_other_op", "")


# ------------------------------------------------------------------ 375


def test_375_judge():
    cfg = sync_exit.configs(3)
    aborted = dict(aborted=1, prof_rc=0, detach_success=1, hung=0, done="0/1", lost_output="5", signature="x")
    silent = dict(aborted, aborted=0)
    schema = dict(aborted, signature=_SIG)
    other = dict(aborted, signature="pool.hpp:12] Check failed: SIGSEGV")
    f = {
        x.where: x
        for x in sync_exit.judge(
            cfg,
            {
                "single_exit": [schema, schema],
                "single_nosync_exit": [schema, other],
                "tree_sync_8s": [dict(aborted, signature="HIPFAIL hipLaunchKernel")],
                "tree_sync": [aborted, silent],
                "single_sync": [aborted],
            },
        )
    }
    assert f["single_exit"].known == "attach_exit_during_detach"
    assert (f["single_nosync_exit"].check, f["single_nosync_exit"].known) == ("trigger_failed_with_other_abort", None)
    assert (f["tree_sync_8s"].check, f["tree_sync_8s"].known) == ("trigger_failed_with_other_abort", None)
    for bad in (dict(hung=1), dict(prof_rc=137), dict(prof_rc=124)):
        ((g,),) = [sync_exit.judge(cfg, {"single_exit": [dict(schema, **bad)]})]
        assert (g.check, g.known) == ("trigger_failed_with_other_abort", None), bad
    assert f["tree_sync"].check == "failed_without_abort_message"
    assert f["tree_sync"].known is None
    assert f["single_sync"].check == "fails_without_the_trigger"
    assert f["single_sync"].known is None


# ------------------------------------------------------------------ 376 / 377 / 378


def test_376_parse_and_judge():
    ok = (
        "hipGetDeviceCount        -> hipSuccess, 1 device(s)\nhipGetDeviceProperties   -> hipSuccess: x, "
        "multiProcessorCount=8\nkernel: 4864 waves ran on 8 distinct CUs (per XCC: 1 1 1 1 1 1 1 1); results correct\n"
        "RESULT: HIP reports multiProcessorCount=8; the kernel ran on 8 CUs, the mask asks for 8\n"
    )
    wrong = ok.replace(
        "8 distinct CUs (per XCC: 1 1 1 1 1 1 1 1)", "304 distinct CUs (per XCC: 38 38 38 38 38 38 38 38)"
    )
    wrong = wrong.replace("ran on 8 CUs", "ran on 304 CUs")
    fail = (
        "hipGetDeviceCount        -> hipErrorUnknown (unknown error)\nRESULT: the application cannot use the GPU "
        "(first failing HIP call: hipGetDeviceCount)\n"
    )
    h = cumask.parse(ok)
    assert h["started"]
    assert h["correct"]
    assert h["cus"] == 8
    assert h["per_xcc"] == "1 1 1 1 1 1 1 1"
    assert cumask.judge_long({"bits_0_7": ("0xff", cumask.parse(ok), h)}) == []
    ((c, _),) = cumask.judge_long({"bits_32_39": ("0xff00000000", cumask.parse(wrong), h)})
    assert c == "wrong_cus_bits_32_39"
    assert cumask.known_key(c, 10) == "roc_global_cu_mask"
    assert cumask.known_key("wrong_cus_bits_0_7", 2) is None  # a short mask on the wrong CUs is new
    ((c, _),) = cumask.judge_small({"0x3": (cumask.parse(fail), h)})
    assert c == "startup_fails_0x3"
    assert cumask.known_key(c) == "roc_global_cu_mask"
    m = {n: (mm, hm) for n, mm, hm in cumask.long_cases(304)}
    assert list(m) == ["bits_0_7", "bits_32_39", "bits_64_71", "all_but_cu0"]
    assert len(m["bits_32_39"][0]) - 2 == 10
    assert len(m["bits_64_71"][0]) - 2 == 18
    assert m["all_but_cu0"][1] == "0:1-303"


def test_376_wgp_gpus_map_each_mask_bit_to_two_cus():
    assert [
        g for g in ("gfx942", "gfx950", "gfx90a", "gfx1030", "gfx1151", "gfx1201", "gfx1250") if cumask.wgp_mode(g)
    ] == [
        "gfx1030",
        "gfx1151",
        "gfx1201",
    ]
    m = {n: (mm, hm) for n, mm, hm in cumask.long_cases(40, wgp=True)}
    assert m == {"bits_0_7": ("0xff", "0:0-15"), "all_but_wgp0": ("0xffffe", "0:2-39")}
    assert cumask.wgp_skipped(40) == ["bits_32_39(CUs 64-79)", "bits_64_71(CUs 128-143)"]
    m = {n: (mm, hm) for n, mm, hm in cumask.long_cases(96, wgp=True)}
    assert m["bits_32_39"] == ("0xff00000000", "0:64-79")
    assert "bits_64_71" not in m
    assert cumask.wgp_skipped(160) == []
    # CI 40-CU Strix Halo: 0xff ran on 16 CUs, which is HIP's WGP expansion; the reference is now CUs 0-15
    roc = {"started": True, "correct": True, "cus": 16, "per_xcc": "", "mp": 4, "first_fail": ""}
    assert cumask.judge_long({"bits_0_7": ("0xff", roc, dict(roc, mp=None))}) == []
    assert cumask.known_key("wrong_cus_bits_32_39", 10, wgp=True) is None  # not analysed on WGP GPUs: new


def test_a_command_that_never_started_is_infra_error():
    loader = "rocprofv3: python3: error while loading shared libraries: libpython3.12.so.1.0"
    for status in (PASS, FAIL, INCONCLUSIVE):
        v = not_started_verdict(Verdict(status, findings=[Finding("x", "y", "z")]), [("run_1", 127, loader)])
        assert v.status == INFRA_ERROR
        assert "run_1 (exit 127)" in v.reason
        assert v.evidence["verdict_before"] == status
    assert not_started_verdict(Verdict(UNSUPPORTED, reason="r"), [("run_1", 127, loader)]).status == UNSUPPORTED
    assert not_started_verdict(Verdict(PASS), []).status == PASS


def test_run_case_reports_other_gpus_processes_apart_from_the_test_gpu(monkeypatch):
    from tests.e2e.profiler import _runner

    seen: dict = {}

    def leftovers(node, before, wait_s, elsewhere):
        seen["wait_s"] = wait_s
        elsewhere.extend([901, 902])
        return []

    monkeypatch.setattr(sqw, "run", lambda ctx: Verdict(PASS))
    monkeypatch.setattr(_runner.gpu_idle, "leftovers", leftovers)
    monkeypatch.setattr(_runner, "conclude", lambda v, known, **kw: seen.update(v=v, kw=kw))
    case = next(c for c in CASES if c.module == "_case_avail_sq_waves_description")
    node = SimpleNamespace(not_started=[], kfd_leftovers=[], unhandled_stalls=list)
    item = object()
    _runner.run_case(SimpleNamespace(case=case, subarea=None, node=node, idle_before={"pids": [900]}, test_item=item))
    from tests.e2e.profiler._constants import INTERMITTENT_KNOWN

    assert seen["kw"] == {"expected": ("sq_waves_description",), "item": item, "intermittent": INTERMITTENT_KNOWN}
    assert seen["wait_s"] == 10.0
    assert seen["v"].status == PASS
    assert seen["v"].evidence["new_gpu_processes_elsewhere_on_the_node"] == [901, 902]
    assert "gpu_processes_after_test" not in seen["v"].evidence


def test_area_library_path_keeps_the_inherited_python_library():
    area_conftest = importlib.import_module("tests.e2e.profiler.conftest")
    ld = {"LD_LIBRARY_PATH": "/rock/lib:/py/3.12/lib:/rock/lib"}
    assert area_conftest._ld_library_path(ld, "/rock") == "/rock/lib:/rock/lib/llvm/lib:/py/3.12/lib"


def test_377_description():
    real = (
        "GPU:2\nName:gfx942\nCounter_Name        :\tSQ_WAVES\nDescription         :\tCount number of waves sent to "
        "distributed sequencers (SQs). This only counts new waves sent since the start of collection. A sum of all "
        "SQ_WAVES values will give the total number of waves started by the application.\n"
        "Block               :\tSQ\nSPM                 :\tSupported\n"
    )
    d = sqw.description(real)
    assert d.startswith("Count number")
    assert "Block" not in d
    bad, rep = sqw.judge(d)
    assert [n for n, _ in bad] == ["sum_is_waves_started", "restored_waves_not_mentioned"]
    assert [n for n, _ in rep] == ["new_waves_only"]
    fixed = (
        "Count number of waves sent to SQs. This only counts new waves sent since the start of collection. "
        "SQ_WAVES - SQ_WAVES_RESTORED gives the number of waves started; restored waves are counted again."
    )
    assert sqw.judge(fixed)[0] == []


def _tp(kernels=gap.N, copies=1, oor=None, rc=0):
    return dict(rc=rc, result=dict(trace_kernels=kernels, trace_gpu_memcpy=copies), window={"ok": 1}, out_of_range=oor)


def _rv(boot=gap.N, mono=0, copies=1):
    return dict(
        rc=0,
        rv3=dict(kernels_in_boottime=boot, kernels_in_monotonic=mono, copies_in_boottime=copies, copies_in_monotonic=0),
    )


def test_378_gap_decides_the_verdict():
    v, found, _ = gap.judge(104.6, _tp(0, 0, oor=11), _rv())
    assert v == "FAIL"
    assert [(c, k) for c, _, k in found] == [("tprof_gpu_events_lost", "kineto_clock_gap")]
    assert gap.judge(104.6, _tp(), _rv())[0] == "PASS"
    v, found, info = gap.judge(0.0, _tp(), _rv(boot=gap.N, mono=gap.N))
    assert v == "UNSUPPORTED"
    assert not found
    assert "rocprofv3_clock=both(no_gap)" in info[-1]
    v, found, _ = gap.judge(0.0, _tp(3, 1), _rv(boot=gap.N, mono=gap.N))
    assert v == "FAIL"
    assert [(c, k) for c, _, k in found] == [("tprof_gpu_events_lost_without_clock_gap", None)]
    v, found, _ = gap.judge(104.6, _tp(0, 0), _rv(boot=0, mono=0))
    assert {c for c, _, _ in found} == {"rocprofv3_kernels_missing", "tprof_gpu_events_lost"}
    assert gap.judge(104.6, _tp(), _rv(copies=0))[0] == "PASS"


def test_378_window_counts():
    ts = {"h/run_kernel_trace.csv": [150, 160, 1150], "h/run_memory_copy_trace.csv": [170]}
    w = dict(boottime_start=100, boottime_end=200, monotonic_start=1100, monotonic_end=1200)
    c = gap.window_counts(ts, w)
    assert c["kernels_in_boottime"] == 2
    assert c["kernels_in_monotonic"] == 1
    assert c["copies_in_boottime"] == 1
    assert c["kernels_total"] == 3
    assert gap.fields("x\nWINDOW boottime_start=1 boottime_end=2 ok=1\n", "WINDOW") == dict(
        boottime_start=1, boottime_end=2, ok=1
    )


# ------------------------------------------------------------------ PyTorch preconditions


class _FakeCtx:
    """Just enough of CaseContext for stack_mismatch: hipconfig --version prints *hipconfig* (rc 0, or rc 1 when
    empty)."""

    made = 0

    def __init__(self, hipconfig: str, installed: bool = True):
        self.node = SimpleNamespace(rock_dir="/r")
        self.work = "/w"
        self._out = hipconfig
        self._installed = installed
        self.ran: list = []
        _FakeCtx.made += 1
        self._host = f"fake{_FakeCtx.made}"

    def facts(self):
        return {"hostname": self._host}  # the hipconfig cache is per node

    def run(self, argv, **_kw):
        if argv[0] == "test":
            return RunResult(rc=0 if self._installed else 1, output="", timed_out=False, duration=0.0)
        self.ran.append(argv)
        return RunResult(rc=0 if self._out else 1, output=self._out, timed_out=False, duration=0.0)


def test_torch_stack_mismatch():
    out = "TORCH_HIP 7.16.1 TORCH 2.15.0+rocm10.2.0\n"
    why = stack_mismatch(_FakeCtx("7.18.1-0000000\n"), out)
    assert "HIP 7.16" in why
    assert "HIP 7.18" in why
    assert "2.15.0+rocm10.2.0" in why
    assert stack_mismatch(_FakeCtx("7.16.1-0\n"), out) == ""
    assert "HIP 7.16.2" in stack_mismatch(_FakeCtx("7.16.2-0\n"), out)  # the patch level counts (one rule for all)
    assert "build" in stack_mismatch(_FakeCtx("7.16.1-26473\n"), "TORCH_HIP 7.16.1-26461 TORCH 2.15\n")
    # hipconfig unreadable: the libamdhip64 torch mapped must lie under --rock-dir, else the check is unverified
    assert stack_mismatch(_FakeCtx(""), out + "TORCH_LIB /r/lib/libamdhip64.so.7\n") == ""
    assert stack_mismatch(_FakeCtx(""), out).startswith("stack check unverified")
    assert stack_mismatch(_FakeCtx("7.18.1\n"), "no version line").startswith("stack check unverified")
    assert "not a ROCm build" in stack_mismatch(_FakeCtx("7.18.1\n"), "TORCH_HIP None TORCH 2.15.0+cpu\n")


def test_torch_missing_hipconfig_is_not_run():
    """A --rock-dir without bin/hipconfig is never run (a failed run would be a not-started command, INFRA_ERROR):
    the stack check falls back to the libamdhip64 torch mapped."""
    from tests.e2e.profiler._torch_env import hipconfig_version

    ctx = _FakeCtx("7.16.1-0\n", installed=False)
    assert hipconfig_version(ctx) == ""
    assert ctx.ran == []
    out = "TORCH_HIP 7.16.1 TORCH 2.15.0\nTORCH_LIB /r/lib/libamdhip64.so.7\n"
    assert stack_mismatch(_FakeCtx("", installed=False), out) == ""


def test_torch_precondition_rule_is_the_area_rule():
    """One PyTorch rule for every sub-area (_torch_env.classify): missing module BLOCKED (a node tool), a broken import
    or a ROCm torch without a GPU INFRA_ERROR, every HIP version component compared, unreadable = unverified."""
    from tests.e2e.profiler._torch_env import classify

    ok = "TORCH_HIP 7.18.26473 TORCH 2.15.0\nTORCH_GPU yes\nTORCH_LIB /opt/r/lib/libamdhip64.so.7\n"
    assert classify(0, ok, "7.18.26473-0000000\n", "/opt/r", "py").status == ""
    assert classify(3, "PROBE_MISSING triton triton\n", "", "/opt/r", "py").status == "BLOCKED"
    assert classify(0, ok.replace("TORCH_GPU yes", "TORCH_GPU no"), "", "/opt/r", "py").status == "INFRA_ERROR"
    assert classify(0, ok, "7.18.26475\n", "/opt/r", "py").status == "UNSUPPORTED"
    assert classify(0, ok.replace("/opt/r/", "/usr/"), "", "/opt/r", "py").stack == "unverified"
    from tests.e2e.profiler._torch_env import extra_failure

    assert extra_failure(1, "ModuleNotFoundError: No module named 'vllm'", "vllm", "py").status == "UNSUPPORTED"
    assert extra_failure(1, "AttributeError: module has no attribute 'async_save'", "x", "py").status == "UNSUPPORTED"
    assert extra_failure(139, "Segmentation fault", "x", "py").status == "INFRA_ERROR"


_SIG = "generateRocpd.cpp:315] [read_schema_file] rocpd_sql_load_schema(ROCPD_SQL_ENGINE_SQLITE3, schema_kin"


def _r375(**kw):
    r = dict(aborted=3, prof_rc=0, detach_success=1, hung=0, done="2/2", lost_output="-", signature=_SIG)
    r.update(kw)
    return r


def test_375_tree_nosync_known_on_gfx1151_only_with_the_signature():
    cfg = sync_exit.configs(3)
    (f,) = sync_exit.judge(cfg, {"tree_nosync": [_r375(), _r375(aborted=6)]}, "gfx1151")
    assert f.known == "attach_exit_during_detach"
    assert f.check.endswith("in_control_on_gfx1151")
    assert sync_exit.judge(cfg, {"tree_nosync": [_r375()]}, "gfx942")[0].known is None
    for bad in (
        dict(aborted=0, signature="no_abort_message"),
        dict(hung=1),
        dict(done="1/2"),
        dict(prof_rc=137),
        dict(signature="F1205 tool.cpp:12] other check"),
    ):
        (f,) = sync_exit.judge(cfg, {"tree_nosync": [_r375(), _r375(**bad)]}, "gfx1151")
        assert f.check == "fails_without_the_trigger"
        assert f.known is None
    (f,) = sync_exit.judge(cfg, {"single_sync": [_r375(done="1/1")]}, "gfx1151")
    assert f.check == "fails_without_the_trigger"
    assert f.known is None


def test_attach_cases_skip_where_ptrace_is_refused():
    from tests.e2e.profiler.conftest import require_ptrace

    attach = {c.id for c in CASES if c.attach}
    assert attach == {"rpo_366_attach_new_queues", "rpo_371_attach_getenv_thread", "rpo_375_attach_sync_output_exit"}
    why = "rocprofv3 --attach cannot ptrace a running process here: PTRACE_SEIZE: errno 1 (Operation not permitted)"
    with pytest.raises(pytest.skip.Exception, match=r"^TEST PLATFORM: rocprofv3 --attach cannot ptrace"):
        require_ptrace(SimpleNamespace(ptrace_denied=lambda: why))
    require_ptrace(SimpleNamespace(ptrace_denied=lambda: ""))


# ------------------------------------------------------------------ known defects each case can report


def _module(c):
    return importlib.import_module(f"tests.e2e.profiler.{c.module}")


def test_expected_known_keys_are_consistent():
    assert known_key_problems(CASES, _module, KNOWN_DEFECTS) == []
    for c in CASES:
        assert set(expected_known(c, _module(c), KNOWN_DEFECTS)) <= set(KNOWN_DEFECTS), c.id


def test_expected_known_keys_come_from_the_case_module():
    exp = {c.id: expected_known(c, _module(c), KNOWN_DEFECTS) for c in CASES}
    assert exp["rpo_370_fork_child_buffer_file"] == (
        "fork_child_buffer",
        "fork_handler_deadlock",
        "signal_pool_release_crash",
    )
    # the module also names kineto_clock_gap, which tags a failure only on a host suspended since boot
    assert "kineto_clock_gap" in module_strings(_module(next(c for c in CASES if c.id.startswith("rpo_373_"))))
    assert exp["rpo_373_proton_late_import_trace"] == (
        "proton_late_exit_abort",
        "proton_late_no_data",
        "proton_late_rocprofv3",
    )
    # the suspend case declares it: its run is about that defect
    assert exp["rpo_378_kineto_suspend_clock_gap"] == ("kineto_clock_gap",)


def test_declared_known_wins_and_problems_are_found():
    c370 = next(c for c in CASES if c.id.startswith("rpo_370_"))
    assert expected_known(dataclasses.replace(c370, known=()), _module(c370), KNOWN_DEFECTS) == ()
    twins = [dataclasses.replace(c370, id="a"), dataclasses.replace(c370, id="b", known=("fork_child_buffer",))]
    assert known_key_problems(twins, _module, KNOWN_DEFECTS) == [
        "a: module _case_fork_child_buffer_file is shared and names ['fork_child_buffer', 'fork_handler_deadlock', "
        "'signal_pool_release_crash']; declare known="
    ]
    bad = [dataclasses.replace(c370, known=("no_such_key",))]
    assert known_key_problems(bad, _module, KNOWN_DEFECTS) == [
        f"{c370.id}: known key 'no_such_key' is not in the known-defect table"
    ]


# ------------------------------------------------------------------ stalls the case did not handle (run_case)


def _stall(label="003_run", stacks=()):
    from tests.common.profiler.node import Stall

    return Stall(label, "no output for 300 s", tuple(stacks))


@pytest.mark.parametrize("status", [PASS, FAIL, UNSUPPORTED, INCONCLUSIVE])
def test_unhandled_stall_is_a_new_hung_finding(status):
    from tests.e2e.profiler._runner import stall_verdict

    base = Verdict(
        status, reason="r", findings=[Finding("a", "chk", "d", "fork_child_buffer")] if status == FAIL else []
    )
    v = stall_verdict(base, [_stall()], KNOWN_DEFECTS)
    assert v.status == FAIL
    hung = [f for f in v.findings if f.check == "HUNG"]
    assert [(f.where, f.known) for f in hung] == [("003_run", None)]
    assert "thread stacks not recorded" in hung[0].detail
    assert v.evidence["stalled_runs"] == [("003_run", "no output for 300 s")]
    assert ("verdict_before_stall" in v.evidence) is (status not in (PASS, FAIL))


def test_stall_in_the_fork_handler_is_the_known_deadlock():
    from tests.e2e.profiler._runner import stall_verdict

    rec = {"pid": 9, "child": True, "fork_handler": True, "note": "", "file": "/w/x.child9.stack.txt"}
    v = stall_verdict(Verdict(PASS), [_stall(stacks=[rec])], KNOWN_DEFECTS)
    assert [f.known for f in v.findings] == ["fork_handler_deadlock"]
    parent = dict(rec, child=False)
    v = stall_verdict(Verdict(PASS), [_stall(stacks=[parent])], KNOWN_DEFECTS)
    assert [f.known for f in v.findings] == [None]


def test_stall_keeps_infra_error_and_names_it():
    from tests.e2e.profiler._runner import stall_verdict

    v = stall_verdict(Verdict(INFRA_ERROR, reason="control failed"), [_stall()], KNOWN_DEFECTS)
    assert v.status == INFRA_ERROR
    assert v.reason.startswith("control failed; stalled runs: 003_run: no output for 300 s")
    assert stall_verdict(Verdict(PASS), [], KNOWN_DEFECTS).status == PASS


def test_case_that_breaks_after_a_stall_becomes_a_fail():
    from tests.e2e.profiler._runner import case_verdict

    class Node:
        def __init__(self, stalls):
            self.stalls = stalls

        def unhandled_stalls(self):
            return self.stalls

    def broken(_ctx):
        raise KeyError("attach_status")

    def fails(_ctx):
        pytest.fail("helper gave no result")

    for run in (broken, fails):
        mod = SimpleNamespace(run=run)
        v = case_verdict(mod, SimpleNamespace(node=Node([_stall()])))
        assert v.status == FAIL
        assert v.reason.startswith("the case stopped after a stalled run:")
    with pytest.raises(KeyError):
        case_verdict(SimpleNamespace(run=broken), SimpleNamespace(node=Node([])))


def test_intermittent_keys_are_in_the_table():
    from tests.e2e.profiler._constants import FORK_HANDLER_KEY, INTERMITTENT_KNOWN

    assert set(KNOWN_DEFECTS) >= INTERMITTENT_KNOWN
    assert FORK_HANDLER_KEY in KNOWN_DEFECTS

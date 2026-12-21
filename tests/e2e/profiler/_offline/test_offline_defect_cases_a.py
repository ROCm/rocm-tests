# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the exit-status, parent-record, CU-mask and PyTorch-rule oracles of cases 365-378. No GPU
required."""

from __future__ import annotations

import importlib
import inspect
import pathlib
import sys

import pytest

from tests.e2e.profiler import (
    _case_att_buffer_full as att,
    _case_fork_child_buffer_file as fork,
    _case_kineto_suspend_clock_gap as gap,
    _case_proton_late_import_exit as pexit,
    _case_proton_late_import_trace as ptrace,
    _case_roc_global_cu_mask as cumask,
    _case_thread_launch_selected_regions as regions,
)

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

CASE_LINE = "CASE launches=100 counted=100 diff=0 launch_errors=0 sync_errors=0 roctx_errors=0 first_error=hipSuccess"


def _src_module(name: str):
    src = str(pathlib.Path(__file__).resolve().parents[1] / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    return importlib.import_module(name)


# ------------------------------------------------------------------ 365


def test_365_an_abort_after_the_case_line_is_a_new_finding():
    r = regions.parse(-6, CASE_LINE, 0)
    assert [c for c, _ in regions.checks("kt_sel_toggle", r)] == ["exit_status"]
    (f,) = regions.tally_findings({("kt_sel_toggle", "exit_status"): ["signal 6 (SIGABRT)"]}, 4)
    assert f.known is None  # a crash is not the lost-launches defect
    assert regions.checks("kt_sel_toggle", regions.parse(0, CASE_LINE, 0)) == []
    lost = CASE_LINE.replace("counted=100 diff=0", "counted=90 diff=10")
    assert [c for c, _ in regions.checks("kt_sel_toggle", regions.parse(1, lost, 0))] == ["lost_launches"]
    # exit 1 with every launch counted contradicts the program's own rule
    assert [c for c, _ in regions.checks("kt_toggle", regions.parse(1, CASE_LINE, 100))] == ["exit_status"]
    assert regions.checks("kt_toggle", regions.parse(124, "", None))[0][0] == "hang"


# ------------------------------------------------------------------ 373 / 374

PHASES_OK = (
    "PHASES import=late backend=default tprof=0 expected=20 pcs_env_before=unset pcs_env_after=ON proton: "
    "k_before=0 k_imported=0 k_session=20 k_after=0 gemm=20 kernel_nodes=5 | ok=1"
)
COMPLETE = {"k_before": 20, "k_imported": 20, "k_session": 20, "k_after": 20, "gemm": 21}
ABORT = "terminate called after throwing an instance of 'std::out_of_range'\n  what():  unordered_map::at\n"


def test_373_late_import_abort_at_exit_is_the_exit_defect():
    r = ptrace.parse(-6, PHASES_OK + "\n" + ABORT, COMPLETE)
    found = [c for c, _ in ptrace.checks("rv3_late_pcs_off", r)]
    assert found == ["exit_failed"]
    assert ptrace.known_key("rv3_late_pcs_off", "exit_failed", r, 0.0) == "proton_late_exit_abort"
    # the what() line alone is the same signature
    r2 = ptrace.parse(134, PHASES_OK + "\n  what():  unordered_map::at\n", COMPLETE)
    assert ptrace.known_key("rv3_late", "exit_failed", r2, 0.0) == "proton_late_exit_abort"
    # not a late import, or another abort: new
    assert ptrace.known_key("rv3_after_import", "exit_failed", r, 0.0) is None
    r3 = ptrace.parse(139, PHASES_OK, COMPLETE)
    assert ptrace.known_key("rv3_late", "exit_failed", r3, 0.0) is None
    assert ptrace.checks("rv3_late", ptrace.parse(0, PHASES_OK, COMPLETE)) == []


def test_374_unordered_map_signature_is_known():
    r = pexit.parse("torch_after", -6, "DONE variant=torch_after kernels_ok=1\n  what():  unordered_map::at\n")
    assert r["out_of_range"]
    assert [c for c, _ in pexit.checks("torch_after", r)] == ["abort_at_exit"]


def test_373_374_378_use_the_area_pytorch_rule():
    """The cases call the area precondition (_torch_env.torch_precondition / check), not an own probe whose every
    failure is TEST PLATFORM."""
    for mod in (ptrace, pexit, gap):
        src = inspect.getsource(mod.run)
        assert "probe(" not in src, mod.__name__
        assert "torch_precondition(" in src or "torch_check(" in src, mod.__name__
    assert ptrace.TORCH_MODULES == ("torch", "triton", "triton.profiler")


# ------------------------------------------------------------------ 375 driver


def _assess(**kw):
    drv = _src_module("attach_duration_driver")
    txt = "STEP pid=11\nDONE pid=11\n"
    base = dict(kids=1, prof_rc=0, target_rc=0, hung=False, lost=[])
    base.update(kw)
    return drv.assess(base.pop("txt", txt), "Detaching from PID 11 :: success\n", **base)


def test_375_driver_judges_the_target_exit_status():
    assert _assess()["verdict"] == "ok"
    r = _assess(target_rc=-11)  # SIGSEGV after DONE: no abort line in the target's log
    assert r["verdict"] == "FAIL"
    assert r["target_rc"] == -11
    assert r["signature"] == "target_exit_-11_no_abort_message"
    assert _assess(target_rc=None, hung=True)["verdict"] == "FAIL"
    assert _assess(prof_rc=137)["signature"] == "rocprofv3_killed_after_180s"
    tree = "STEP pid=11\nSTEP pid=12\nDONE pid=11\nDONE pid=12\nPARENT child=11 exit=0 signal=0\n"
    assert _assess(txt=tree, kids=2)["verdict"] == "ok"
    assert _assess(txt=tree, kids=2, target_rc=1)["verdict"] == "FAIL"


# ------------------------------------------------------------------ 372 / 378


def test_372_small_buffer_run_with_a_wrong_result_is_new():
    r = att.result(0, "no result line", None, 64 * 1024 * 32)
    assert att.checks("all_se_small", r) == [("workload_wrong", "exit 0 without a DONE ok=1 line")]
    assert att.checks("all_se_small", att.result(0, "DONE k_long ok=1", None, 1 << 21)) == []


def test_378_exit_status_of_the_profiled_runs():
    tp = dict(rc=-11, result=dict(trace_kernels=gap.N, trace_gpu_memcpy=1), window={"ok": 1}, out_of_range=None)
    rv = dict(
        rc=0, rv3=dict(kernels_in_boottime=gap.N, kernels_in_monotonic=0, copies_in_boottime=1, copies_in_monotonic=0)
    )
    v, found, _ = gap.judge(104.6, tp, rv)
    assert v == "FAIL"
    assert [(c, k) for c, _, k in found] == [("tprof_exit_status", None)]
    v, found, _ = gap.judge(104.6, dict(tp, rc=0), dict(rv, rc=134))
    assert [(c, k) for c, _, k in found] == [("rocprofv3_exit_status", None)]


# ------------------------------------------------------------------ 370


def test_370_missing_parent_folder_does_not_count_the_child_as_parent():
    scan = {"subdirs": ["101"], "csv_lines": {"101/run_hip_api_trace.csv": 84096}}
    r = fork.result("compiler_csv_exit", 0, "PARENT parent_pid=100 child=101 ok=1\n", scan)
    assert r["parent"] is None
    assert r["child"] == 84096
    checks = [c for c, _ in fork.checks("compiler_csv_exit", r)]
    assert "parent_records_lost" in checks
    # both folders: the printed parent pid decides, whatever the order
    scan2 = {
        "subdirs": ["99", "100"],
        "csv_lines": {"100/run_hip_api_trace.csv": 84096, "99/run_hip_api_trace.csv": 5},
    }
    r = fork.result("compiler_csv_exit", 0, "PARENT parent_pid=100 child=99 ok=1\n", scan2)
    assert (r["parent"], r["child"]) == (84096, 5)


# ------------------------------------------------------------------ 376


def test_376_a_32_cu_gpu_runs_the_masks_that_fit():
    nowgp = [n for n, _, _ in cumask.long_cases(32)]
    assert nowgp == ["bits_0_7", "all_but_cu0"]  # bits 32-39 need 40 CUs
    wgp = {n: (m, h) for n, m, h in cumask.long_cases(32, wgp=True)}
    assert wgp == {"bits_0_7": ("0xff", "0:0-15"), "all_but_wgp0": ("0xfffe", "0:2-31")}
    assert [n for n, _, _ in cumask.long_cases(40)] == ["bits_0_7", "bits_32_39", "all_but_cu0"]
    # a start-up failure is the known defect only on a GPU with fewer than 32 CUs
    assert cumask.known_key("startup_fails_bits_0_7", 2, True, small=True) == "roc_global_cu_mask"
    assert cumask.known_key("startup_fails_bits_0_7", 2, True, small=False) is None
    fail = cumask.parse("hipGetDeviceCount        -> hipErrorUnknown\n(first failing HIP call: hipGetDeviceCount)\n")
    ok = cumask.parse("hipGetDeviceCount        -> hipSuccess\nkernel ran on 8 CUs; results correct\n")
    ((c, _),) = cumask.judge_long({"bits_0_7": ("0xff", fail, ok)})
    assert c == "startup_fails_bits_0_7"

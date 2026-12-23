# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the perturbation cases' exit-status, refusal and reader rules: a profiled run that crashes after
writing complete records must not pass, an unprofiled run that fails is INFRA_ERROR, refusals follow the shared
``refusal_outcome`` rule and known-defect keys need the defect's signature. No GPU required."""

from __future__ import annotations

import importlib
import pathlib
import subprocess
import sys

import pytest

from tests.common.profiler.verdict import BLOCKED, FAIL, INCONCLUSIVE, INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._subarea import shared_programs
from tests.e2e.profiler.perturbation import _util

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

DRIVERS = pathlib.Path(__file__).resolve().parents[1] / "drivers"
CRASH = 139  # SIGSEGV in shell form


def _mod(name: str):
    return importlib.import_module(f"tests.e2e.profiler.perturbation.{name}")


def _driver(name: str):
    sys.path.insert(0, str(DRIVERS))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(DRIVERS))


def _checks(v) -> set:
    return {f.check for f in v.findings}


def _keys(v) -> set:
    return {f.known for f in v.findings}


def test_run_exits_and_with_exit_findings() -> None:
    f, infra = _util.run_exits(
        [{"rc": 0, "profiled": False, "where": "none"}, {"rc": CRASH, "profiled": True, "where": "kt"}]
    )
    assert infra is None
    assert [(x.where, x.check, x.known) for x in f] == [("kt", "run_failed", None)]
    f, infra = _util.run_exits(
        [{"rc": 1, "profiled": False, "where": "none"}, {"rc": CRASH, "profiled": True, "where": "kt"}]
    )
    assert f == []
    assert infra.status == INFRA_ERROR
    assert "none: exit 1" in infra.reason
    assert _util.run_exits([None, {"rc": 143, "profiled": True, "where": "t", "expected": (0, 143)}]) == ([], None)
    v = _util.with_exit_findings(Verdict(PASS), f or [Finding("kt", "run_failed", "signal 11 (SIGSEGV)")])
    assert v.status == FAIL
    v = _util.with_exit_findings(Verdict(INFRA_ERROR, reason="x"), [Finding("kt", "run_failed", "y")])
    assert v.status == FAIL
    assert v.reported
    assert _util.with_exit_findings(Verdict(INFRA_ERROR, reason="x"), []).status == INFRA_ERROR


def test_pmc_two_process_exits() -> None:
    m = _mod("_case_pmc_two_process")
    good = {
        "solo": {"a": {"mode": 1216.0}, "rc": {"a": 0}},
        "pair": {"rc": {"a": 0, "b": 0}, "tail": {"a": "", "b": ""}, "ready": {"a": True, "b": True}},
        "pair_a": {"n": 2000},
        "pair_b": {"n": 2000},
    }
    assert m.judge(good).status == PASS
    crash = dict(good, pair=dict(good["pair"], rc={"a": 0, "b": CRASH}))
    v = m.judge(crash)
    assert v.status == FAIL
    assert _checks(v) == {"run_failed"}
    assert _keys(v) == {None}
    # a refused second session may write nothing: reported; the first process must still have all its dispatches
    refused = dict(
        good,
        pair=dict(
            good["pair"],
            rc={"a": 0, "b": 1},
            tail={"a": "", "b": "[rocprofv3] Fatal error: --pmc is not supported here"},
            ready={"a": True, "b": False},
        ),
        pair_b={"n": 0},
    )
    v = m.judge(refused)
    assert v.status == PASS
    assert "refused" in v.reported[0]
    assert _checks(m.judge(dict(refused, pair_a={"n": 1000}))) == {"first_process_recorded_fewer_dispatches"}
    # 1,000 + 1,000 is not "the first process has all its dispatches"
    split = dict(good, pair_a={"n": 1000}, pair_b={"n": 1000})
    assert _checks(m.judge(split)) == {
        "first_process_recorded_fewer_dispatches",
        "second_process_recorded_fewer_dispatches",
    }
    assert _checks(m.judge(dict(good, solo={"a": {"mode": 1216.0}, "rc": {"a": CRASH}}))) == {"run_failed"}


def test_blocking_wait_spin_exits() -> None:
    m = _mod("_case_blocking_wait_spin")
    ok = {
        "none": {"cpu": "5", "thread": "5", "rc": 0},
        "kernel": {"cpu": "105", "thread": "5", "rc": 0},
        "sys": {"cpu": "6", "thread": "6", "rc": 0},
    }
    assert m.judge(ok).status == PASS
    v = m.judge(dict(ok, sys={"cpu": "6", "thread": "6", "rc": CRASH}))
    assert v.status == FAIL
    assert "run_failed" in _checks(v)
    assert m.judge(dict(ok, none={"cpu": "5", "thread": "5", "rc": 1})).status == INFRA_ERROR
    # a profiled run without the per-thread figure is not the known spin
    v = m.judge(dict(ok, kernel={"cpu": "5", "rc": 0}))
    assert _checks(v) == {"no_wait_thread_figure"}
    assert _keys(v) == {None}


def test_signal_stop_exits() -> None:
    m = _mod("_case_signal_stop")
    ok = {
        "signals": {
            "TERM": {"rc": 143, "kernels": 9},
            "INT": {"rc": 0, "kernels": 9},
            "KILL": {"rc": 137, "kernels": 0, "unreadable": 1},
        }
    }
    v = m.judge(ok)
    assert v.status == PASS
    assert v.reported
    crash = {"signals": dict(ok["signals"], TERM={"rc": CRASH, "kernels": 9})}
    v = m.judge(crash)
    assert v.status == FAIL
    assert _checks(v) == {"run_failed"}
    abort = {"signals": dict(ok["signals"], INT={"rc": 134, "kernels": 9})}
    assert _checks(m.judge(abort)) == {"run_failed"}
    cut = {"signals": dict(ok["signals"], TERM={"rc": 143, "kernels": 0, "unreadable": 2})}
    assert _checks(m.judge(cut)) == {"trace_unreadable"}


def test_pcs_two_settings_exits_and_signatures() -> None:
    m = _mod("_case_pcs_two_settings")
    same = {"ra": 0, "sa": 50, "rb": 0, "sb": 20, "overlapped": True, "msg": "", "opt_app": []}
    assert m.judge({"same": same}).status == PASS
    # a crash of the second process is not a refusal and not the known message defect
    v = m.judge({"same": dict(same, rb=CRASH, sb=0, b_tail="Segmentation fault")})
    assert _checks(v) == {"run_failed"}
    assert _keys(v) == {None}
    # exit 0 with no samples is new
    assert _keys(m.judge({"same": dict(same, sb=0)})) == {None}
    # the other GPU: B crashing is new; only a refusal is the known hidden-GPU session defect
    other = {"ra": 0, "sa": 50, "rb": CRASH, "sb": 0, "overlapped": True, "opt_app": [], "b_tail": "Aborted"}
    v = m.judge({"same": same, "other": other})
    assert _keys(v) == {None}
    assert m.judge({"same": same, "other": dict(other, rb=0, sb=0, b_tail="")}).status == FAIL
    v = m.judge({"same": same, "other": dict(other, rb=0, sb=9, ra=CRASH)})
    assert [f.where for f in v.findings] == ["other_gpu_a"]
    assert _checks(m.judge({"same": dict(same, sb_unreadable=1)})) == {"second_samples_unreadable"}


def test_pcs_attach_recovery_exits() -> None:
    m = _mod("_case_pcs_attach_recovery")
    cyc = [{"rc": 0, "samples": 100, "after": 10.2, "alive": True}] * 10
    assert m.judge({"base": 10.0, "cycles": cyc}).status == PASS
    v = m.judge({"base": 10.0, "cycles": [dict(cyc[0], rc=CRASH), *cyc[1:]]})
    assert _checks(v) == {"run_failed"}
    v = m.judge({"base": 10.0, "cycles": [dict(cyc[0], unreadable=1), *cyc[1:]]})
    assert _checks(v) == {"samples_unreadable"}
    v = m.judge({"base": 10.0, "cycles": [dict(cyc[0], after=None), *cyc[1:]]})
    assert _checks(v) == {"no_steps_after_detach"}


def test_pcs_attach_recovery_driver_takes_steps_after_the_detach(tmp_path) -> None:
    drv = _driver("pcs_attach_recovery")
    log = tmp_path / "t.log"
    log.write_text("".join(f"STEP i={i} ms={v}\n" for i, v in enumerate([10, 10, 50, 50, 11, 11, 11, 11, 11, 99])))
    assert drv.after_detach(str(log), 2, None, limit=0.1) == 11.0  # steps 3..7 after the one in flight at line 2
    assert drv.after_detach(str(log), 6, None, limit=0.1) is None  # fewer than 5 after the detach


def test_pcs_stop_under_preemption_exits_and_load() -> None:
    m = _mod("_case_pcs_stop_under_preemption")
    base = {"runs": 2, "hangs": 0, "faults": 0, "opt_app": []}
    ex = [{"run": 1, "rc": 143, "hung": False, "neighbour_rc": [143, 0]}, {"run": 2, "rc": 0, "hung": False}]
    over = [{"queues": 30, "hqds": 24}, {"queues": 12, "hqds": 24}]
    assert m.judge(dict(base, exits=ex, load=over)).status == PASS
    v = m.judge(dict(base, exits=[dict(ex[0], rc=CRASH), ex[1]], load=over))
    assert _checks(v) == {"run_failed"}
    assert m.judge(dict(base, exits=[dict(ex[0], neighbour_rc=[1, 0]), ex[1]], load=over)).status == INFRA_ERROR
    under = [{"queues": 12, "hqds": 24}] * 2
    assert m.judge(dict(base, exits=ex, load=under)).status == INCONCLUSIVE
    v = m.judge(dict(base, exits=ex, load=[{"queues": None, "hqds": 24}]))
    assert v.status == PASS
    assert "not_checked" in v.evidence["oversubscribed_runs"]


MQD_OK = {
    "n0": 4,
    "target_alive": True,
    "n1": 4,
    "n0p": 4,
    "target_alive_p": True,
    "n2": 4,
    "d1": "none",
    "d2": "none",
    "ob_w": 0,
    "ob_n": 300,
    "ob_rc": 0,
    "oa_w": 0,
    "oa_n": 300,
    "oa_rc": 0,
    "pmc_rows": 10,
    "pcs_samples": 10,
    "attach_pmc": {"rc": 0, "tail": ""},
    "attach_pcs": {"rc": 0, "tail": ""},
}


def test_mqd_restored_exits_and_dead_target() -> None:
    m = _mod("_case_mqd_restored")
    assert m.judge(MQD_OK).status == PASS
    v = m.judge(dict(MQD_OK, attach_pmc={"rc": CRASH, "tail": "Segmentation fault"}))
    assert _checks(v) == {"run_failed"}
    assert _checks(m.judge(dict(MQD_OK, oa_rc=134))) == {"run_failed"}
    # the attach-ready target died before the first read: a finding, not "debugfs not readable"
    dead = {"n0": 0, "target_alive": False, "target_rc": 134, "target_tail": "Aborted"}
    v = m.judge(dead)
    assert v.status == FAIL
    assert _checks(v) == {"attach_ready_target_died"}
    assert m.judge({"n0": -1, "target_alive": True}).status == BLOCKED
    assert m.judge({"n0": 0, "target_alive": True}).status == BLOCKED
    v = m.judge(dict(MQD_OK, target_rc=CRASH))
    assert "attach_ready_target_died" in _checks(v)
    v = m.judge(dict(MQD_OK, self_changing_pmc="q0.se4"))
    assert v.status == PASS
    assert "change without a profiler" in v.reported[0]


def test_mqd_restored_driver_leaves_out_self_changing_fields(tmp_path) -> None:
    drv = _driver("mqd_restored")

    def dump(name, w11, w12):
        words = ["00000000"] * 8
        words[11 - 8], words[12 - 8] = w11, w12
        (tmp_path / f"{name}.txt").write_text(
            "Process 5\n  Compute queue on device 1\n    00000020: " + " ".join(words) + "\n"
        )

    fmap = {"compute_pipelinestat_enable": 11, "compute_perfcount_enable": 12}
    dump("b1", "00000001", "00000000")
    dump("b2", "00000002", "00000000")  # dword 11 moves on its own
    dump("a", "00000003", "00000001")  # dword 12 set by the profiler
    skip = drv.self_changing(str(tmp_path), "b1", "b2", fmap)
    assert skip == {(0, "compute_pipelinestat_enable")}
    assert drv.changed(str(tmp_path), "b1", "a", fmap, skip) == "q0.compute_perfcount_enable:00000000->00000001"
    assert "compute_pipelinestat_enable" in drv.changed(str(tmp_path), "b1", "a", fmap)


def test_att_with_debugger_exits_and_refusal_words() -> None:
    m = _mod("_case_att_with_debugger")
    agents = "  1 AMDGPU Agent (GPUID 1)\n"
    assert m.judge({"gdb_rc": 0, "target_rc": 0, "att_files": 8, "gdb": agents}).status == PASS
    v = m.judge({"gdb_rc": 0, "target_rc": CRASH, "att_files": 8, "gdb": agents, "target_tail": "Segmentation fault"})
    assert _checks(v) == {"run_failed"}
    # a generic fatal rocgdb error does not name the conflict
    v = m.judge({"gdb_rc": 1, "target_rc": 0, "att_files": 8, "gdb": "Fatal error: something not supported\n"})
    assert _checks(v) == {"debugger_silently_sees_nothing"}
    v = m.judge({"gdb_rc": CRASH, "target_rc": 0, "att_files": 8, "gdb": "amd-dbgapi: thread trace is active\n"})
    assert _checks(v) == {"debugger_did_not_finish"}


def test_pmc_pcs_one_process_exits_and_refusal() -> None:
    m = _mod("_case_pmc_pcs_one_process")
    exact = {"n": 2000, "off_mode": 0}
    v = m.judge({"rc": CRASH, "hung": False, "faults": 0, "counter": exact, "tail": "Segmentation fault"})
    assert v.status == FAIL
    assert _checks(v) == {"run_failed"}
    # a "cannot" line that is not a rocprofv3 refusal, or a refusal after the program ran, is not a refusal
    assert (
        m.judge({"rc": 1, "hung": False, "faults": 0, "counter": {"n": 0}, "tail": "cannot open file"}).status == FAIL
    )
    refusal = "[rocprofv3] Fatal error: PC sampling and --pmc cannot be combined"
    ran = {"rc": 1, "hung": False, "faults": 0, "counter": exact, "tail": refusal, "ran": True}
    assert m.judge(ran).status == FAIL


def _ss_line(kind: str, steps: str) -> str:
    return (
        f"SS mode={kind} base_ms=2.0 end_ms=2.0 median_after_stop_pct=1.0 worst_after_stop_pct=3.0 empty_windows=0 "
        f"stop_ms=25.0 burst_ms=0.0 steps_ms={steps}"
    )


def _ss_runs(prof_cycle=None) -> list[dict]:
    def steps(cyc, r):
        f = 1 + 0.001 * (r % 3 - 1)
        return ",".join(f"{v * f:.4f}" for v in [2.0] * 20 + list(cyc) * 20)

    pc = prof_cycle or [2.0] * 5 + [2.6, 2.2, 3.2] + [2.0] * 8
    runs = []
    for r in (1, 2, 3):
        for k in ("prof", "ctrl", "prof_read", "ctrl_burst"):
            cyc = pc if k == "prof" else [2.0] * 16
            runs.append({"run": r, "kind": k, "rc": 0, "hung": False, "line": _ss_line(k, steps(cyc, r))})
    return runs


def test_tprof_start_stop_exits_order_and_own_stall() -> None:
    m = _mod("_case_tprof_start_stop")
    runs = _ss_runs()
    warm = {"run": "warmup", "kind": "ctrl", "rc": 0, "hung": False, "line": "SS mode=ctrl"}
    assert m.judge({"warmup": warm, "runs": runs}).status == PASS
    crash = [dict(x, rc=CRASH) if (x["kind"], x["run"]) == ("prof", 2) else x for x in runs]
    v = m.judge({"warmup": warm, "runs": crash})
    assert v.status == FAIL
    assert "run_failed" in _checks(v)
    ctrl_fail = [dict(x, rc=1) if (x["kind"], x["run"]) == ("ctrl", 2) else x for x in runs]
    assert m.judge({"warmup": warm, "runs": ctrl_fail}).status == INFRA_ERROR
    assert m.judge({"warmup": dict(warm, rc=1), "runs": runs}).status == INFRA_ERROR
    # the stall is measured against each process's own pre-window steps: a process on a slower level (3 ms) whose
    # window steps are as long as its own steps has no stall
    assert m.own_stall([2.0] * 20 + [3.0] * 5 + [3.0, 3.0, 3.0] + [3.0] * 8, 20) == 0.0
    assert m.own_stall([2.0] * 20 + [2.0] * 5 + [2.5, 2.0, 8.0] + [2.0] * 8, 20) == 6.0
    for o in m.run_orders(6):
        assert sorted(o) == sorted(m.KINDS)
        assert o.index("prof_read") < o.index("ctrl_burst")


def test_tprof_queue_priority_exits_and_phases() -> None:
    m = _mod("_case_tprof_queue_priority")
    a = "queues=3 priorities=1:0/1:0/2:15 raised=1"
    both = {"off": True, "on": True}
    assert m.judge({"off": a, "on": a, "reached": both, "rc": 0}).status == PASS
    v = m.judge({"off": a, "on": a, "reached": both, "rc": CRASH, "tail": "Segmentation fault"})
    assert _checks(v) == {"run_failed"}
    # dead before the unprofiled phase: INFRA_ERROR, not "needs host pids"
    assert m.judge({"reached": {"off": False}, "rc": 1, "died_before": "off"}).status == INFRA_ERROR
    v = m.judge({"off": a, "reached": {"off": True, "on": False}, "rc": 134, "died_before": "on"})
    assert v.status == FAIL
    assert m.judge({"off": "unreadable", "on": "unreadable", "reached": both, "rc": 0}).status == BLOCKED


def _victim_cycle(alone=10.0, with_=10.0, **kw) -> dict:
    c = {
        "session_started": True,
        "alone": [alone] * 5,
        "alone_after": [alone] * 5,
        "with": [with_] * 5,
        "hipfail": "",
        "rc_alone": [0] * 10,
        "rc_with": [0] * 5,
        "daemon_rc": 0,
        "session_total": 123456,
    }
    c.update(kw)
    return c


def test_device_counter_lock_victim_exits_and_positive_control() -> None:
    m = _mod("_case_device_counter_lock_victim")

    def res(*cycles):
        return {"cycles": list(cycles), "opt_app": [{}] * len(cycles)}

    assert m.judge(res(*[_victim_cycle()] * 3)).status == PASS
    # a crashed victim next to the session is a finding, not a fast run
    v = m.judge(res(_victim_cycle(rc_with=[0, CRASH, 0, 0, 0]), _victim_cycle(), _victim_cycle()))
    assert _checks(v) == {"unprofiled_victim_fails_next_to_the_device_counter_session"}
    assert m.judge(res(_victim_cycle(rc_alone=[1] + [0] * 9))).status == INFRA_ERROR
    v = m.judge(res(_victim_cycle(session_total=0), _victim_cycle(), _victim_cycle()))
    assert _checks(v) == {"device_counter_session_counted_nothing"}
    v = m.judge(res(_victim_cycle(daemon_rc=CRASH), _victim_cycle(), _victim_cycle()))
    assert _checks(v) == {"run_failed"}
    # alone runs before and after the session are pooled
    v = m.judge(res(*[_victim_cycle(alone_after=[12.0] * 5, with_=11.0)] * 3))
    assert v.status == PASS


def test_attach_ready_collectives_exits() -> None:
    m = _mod("_case_attach_ready_collectives")
    ok = {"ready": 0, "plain": 0, "ready_rc": [0] * 40, "plain_rc": [0] * 10, "ready_runs": 40, "plain_runs": 10}
    assert m.judge(ok, 8).status == PASS
    v = m.judge(dict(ok, ready_rc=[0] * 39 + [134], tails={"ready40": "terminate called"}), 8)
    assert _checks(v) == {"run_failed"}
    assert _checks(m.judge(dict(ok, ready_rc=[0] * 39 + [124]), 8)) == {"hung"}
    assert m.judge(dict(ok, plain_rc=[1] + [0] * 9), 8).status == INFRA_ERROR
    assert m.judge(dict(ok, ready=2), 8).findings[0].check == "memory_access_faults"


def test_ptl_state_pmc_exits() -> None:
    m = _mod("_case_ptl_state_pmc")
    ok = {"before": "1:0", "pmc_during": "0:0", "pmc_after": "1:0", "pmc_rc": 0}
    assert m.judge(ok).status == PASS
    assert _checks(m.judge(dict(ok, pmc_rc=CRASH))) == {"run_failed"}
    assert _checks(m.judge(dict(ok, devcnt_before="1:0", devcnt_after="1:0", devcnt_rc=134))) == {"run_failed"}


def test_stream_deadlock_judges_the_kept_alive_control() -> None:
    m = _mod("_case_stream_deadlock")

    def runs(**over):
        out = []
        for mode, count in (("none", 2), ("kernel", 2), ("sys", 3), ("hip_runtime", 3), ("sys_keep", 2)):
            for r in range(1, count + 1):
                x = {"mode": mode, "run": r, "rc": 0, "hung": False, "done": True}
                x.update(over.get(f"{mode}{r}", {}))
                out.append(x)
        return {"runs": out, "gdb": True}

    assert m.judge(runs()).status == PASS
    hang = {"rc": 124, "hung": True, "done": False}
    v = m.judge(runs(sys_keep1=dict(hang, stacks="no_stack")))
    assert _checks(v) == {"hang_with_streams_kept_alive"}
    assert _keys(v) == {None}
    v = m.judge(runs(sys_keep1=dict(hang, stacks="async_callback_deadlock", detail="d")))
    assert _keys(v) == {"stream_cycle_deadlock"}
    # without gdb a stackless kept-alive hang stays new
    r = runs(sys_keep2=dict(hang, stacks="no_stack"))
    r["gdb"] = False
    assert _keys(m.judge(r)) == {None}
    v = m.judge(runs(sys_keep1={"rc": CRASH, "done": True}))
    assert _checks(v) == {"runs_exit_without_DONE_under_profiler"}


def test_pending_commands_exits() -> None:
    m = _mod("_case_pending_commands")
    ok = {k: {"rc": 0, "kernels": 20000} for k in ("sys", "hip_runtime", "legacy")}
    v = m.judge(dict(ok, sys={"rc": CRASH, "kernels": 20000}))
    assert _checks(v) == {"run_failed"}
    assert _checks(m.judge(dict(ok, legacy={"rc": 0, "kernels": 0, "unreadable": 1}))) == {"trace_unreadable"}


def _dcn_row(mode, total, e, users=None, **kw):
    r = {
        "mode": mode,
        "run": 1,
        "total": total,
        "expected_waves": e,
        "daemon_rc": 0,
        "daemon_alive_at_end": mode != "pmc_alone",
        "users_failed": 0,
        "user_dispatches": 0 if mode == "plain" else 32000,
        "user_wrong_dispatches": 0,
        "users": users if users is not None else [{"gpu": "0", "rc": 0, "ran": True, "tail": ""}],
    }
    r.update(kw)
    return r


def test_site_counter_daemon_crash_is_not_loud() -> None:
    m = _mod("_case_site_counter_daemon")
    e = 4000 * 1216
    ok = {"rows": [_dcn_row("plain", e, e), _dcn_row("pmc", e, e), _dcn_row("pmc_alone", None, e)]}
    assert m.judge(ok).status == PASS
    crash_user = [{"gpu": "0", "rc": CRASH, "ran": False, "tail": "Segmentation fault"}]
    blind_crash = {
        "rows": [
            _dcn_row("plain", e, e),
            _dcn_row("pmc", 2432, e, users=crash_user, users_failed=1, conflict_lines=1),
            _dcn_row("pmc_alone", None, e),
        ]
    }
    v = m.judge(blind_crash)
    assert v.status == FAIL
    assert _checks(v) == {"run_failed"}
    assert _keys(v) == {None}
    refused_user = [
        {
            "gpu": "0",
            "rc": 1,
            "ran": False,
            "tail": "[rocprofv3] Fatal error: counter collection conflicts with another session",
        }
    ]
    refused = {
        "rows": [
            _dcn_row("plain", e, e),
            _dcn_row("pmc", 2432, e, users=refused_user, users_failed=1),
            _dcn_row("pmc_alone", None, e),
        ]
    }
    assert m.judge(refused).status == PASS
    # the control users under --pmc without the daemon failed or wrote nothing: INFRA_ERROR
    bad_ctrl = {
        "rows": [_dcn_row("plain", e, e), _dcn_row("pmc", e, e), _dcn_row("pmc_alone", None, e, users_failed=1)]
    }
    assert m.judge(bad_ctrl).status == INFRA_ERROR
    no_rows = {
        "rows": [_dcn_row("plain", e, e), _dcn_row("pmc", e, e), _dcn_row("pmc_alone", None, e, user_dispatches=0)]
    }
    assert m.judge(no_rows).status == INFRA_ERROR
    short = {
        "rows": [
            _dcn_row("plain", e, e),
            _dcn_row("pmc", e, e, daemon_alive_at_end=False),
            _dcn_row("pmc_alone", None, e),
        ]
    }
    assert m.judge(short).status == INFRA_ERROR
    assert _checks(m.judge({"rows": [_dcn_row("plain", e, e, daemon_rc=CRASH), *ok["rows"][1:]]})) == {"run_failed"}


def test_site_counter_daemon_conflict_pattern_is_narrow() -> None:
    drv = _driver("site_counter_daemon")
    assert drv.CONFLICT.search("another session is already using the device counters")
    assert not drv.CONFLICT.search("W1210 counters may be inaccurate")
    assert not drv.CONFLICT.search("GPU device could not be locked for profiling due to lack of permissions")


CK = {
    "rc": 0,
    "line": "CKPT world=8 steps=60 step_ms_median=100.0 ckpt_step_ms_median=150.0 saves=2 finite=True",
    "saves_on_disk": 2,
    "ranks_with_kernels": 8,
}
CK_RES = {
    "ck_none": CK,
    "ck_kernel": CK,
    "ck_tprof": CK,
    "traces": "TRACES files=8 files_with_kernels=8 kernels=900 bytes=1 unreadable=0 per_file=1",
    "hang_none": {"wall_s": 120, "fr_dumps": 7, "hang_started": 8},
    "hang_kernel": {"wall_s": 130, "fr_dumps": 7, "ranks_with_kernels": 8, "hang_started": 8},
}


def test_ckpt_flight_recorder_exits_and_preconditions() -> None:
    m = _mod("_case_ckpt_flight_recorder")
    assert m.judge(CK_RES, 8).status == PASS
    assert m.judge(dict(CK_RES, ck_none=dict(CK, rc=1)), 8).status == INFRA_ERROR
    assert m.judge(dict(CK_RES, ck_none=dict(CK, saves_on_disk=1)), 8).status == INFRA_ERROR
    v = m.judge(dict(CK_RES, ck_kernel=dict(CK, rc=CRASH)), 8)
    assert _checks(v) == {"run_failed"}
    assert m.judge({"disk_free_gb": 12.0, "disk_needed_gb": 40.0}, 8).status == BLOCKED
    assert m.judge(dict(CK_RES, hang_none={"wall_s": 120, "fr_dumps": 7, "hang_started": 7}), 8).status == INFRA_ERROR
    assert m.judge(dict(CK_RES, hang_none={"wall_s": 700, "fr_dumps": 7, "hang_started": 8}), 8).status == INFRA_ERROR
    v = m.judge(dict(CK_RES, hang_kernel=dict(CK_RES["hang_kernel"], hang_started=6)), 8)
    assert _checks(v) == {"hang_not_started_on_every_rank"}
    assert m.judge(dict(CK_RES, traces="TRACES_ERROR count_torch_traces.py ran over 600 s"), 8).status == INCONCLUSIVE


def test_ckpt_driver_catches_the_trace_count_time_out(monkeypatch) -> None:
    drv = _driver("ckpt_flight_recorder")

    def slow(*a, **kw):
        raise subprocess.TimeoutExpired("count", 600)

    monkeypatch.setattr(drv.subprocess, "run", slow)
    assert drv.count_traces({"python": "python3", "workloads": "/x"}, "/tp").startswith("TRACES_ERROR")


def test_large_solver_counters_exits_and_unprofiled_solve() -> None:
    m = _mod("_case_large_solver_counters")
    line = "SOLVER n=1000 info=0,0 resid=1e-14"
    res = {
        "none": {"rcs": {"0": 0}, "wall_s": 100},
        "pmc": {"rcs": {"0": 0}, "wall_s": 200},
        "gpus": {"0": {"none": line, "pmc": line, "dispatches": 10, "covered": 10}},
    }
    assert m.judge(res, {}).status == PASS
    bad0 = dict(res, gpus={"0": dict(res["gpus"]["0"], none="SOLVER n=1000 info=0,0 resid=1e-3")})
    assert m.judge(bad0, {}).status == INFRA_ERROR
    v = m.judge(dict(res, pmc={"rcs": {"0": CRASH}, "wall_s": 200}), {})
    assert _checks(v) == {"run_failed"}
    v = m.judge(dict(res, gpus={"0": dict(res["gpus"]["0"], unreadable=1)}), {})
    assert _checks(v) == {"trace_unreadable"}


def test_pcs_neighbour_buslocks_exits_and_checked_key() -> None:
    m = _mod("_case_pcs_neighbour_buslocks")

    def pairs(**kw):
        p = {
            "alone": [1.0, 2.0],
            "with": [1.02, 2.0],
            "buslocks": 10,
            "running_at_end": True,
            "agg_rc": None,
            "agg_stop_rc": 143,
            "victim_rc": {"alone": 0, "with": 0},
            "copy_timed_out": {"alone": False, "with": False},
            "other_gpu_processes": 0,
        }
        p.update(kw)
        return [dict(p) for _ in range(5)]

    def res(ps):
        return {
            "opt_app": [{}],
            "buslocks_idle": 0,
            "stochastic_interval": "",
            "methods": {"host_trap": {"pairs": ps, "hipfail": "", "agg_check": {}}},
        }

    assert m.judge(res(pairs())).status == PASS
    assert m.judge(res(pairs(victim_rc={"alone": 1, "with": 0}))).status == INFRA_ERROR
    assert m.judge(res(pairs(copy_timed_out={"alone": True, "with": False}))).status == INFRA_ERROR
    v = m.judge(res(pairs(victim_rc={"alone": 0, "with": CRASH})))
    assert "unprofiled_victim_fails_next_to_pc_sampling" in _checks(v)
    v = m.judge(res(pairs(agg_stop_rc=CRASH, agg_tail="Segmentation fault")))
    assert _checks(v) == {"run_failed"}
    # the slowdown was never judged when the sampled process ended early: the bus-lock key is not marked checked
    v = m.judge(res(pairs(running_at_end=False, agg_rc=134)))
    assert v.status == FAIL
    assert not v.checked


def test_pcs_neighbour_driver_survives_a_copy_loop_time_out(monkeypatch) -> None:
    drv = _driver("pcs_neighbour_buslocks")

    def slow(*a, **kw):
        raise subprocess.TimeoutExpired("copy", drv.COPY_LIMIT)

    monkeypatch.setattr(drv.subprocess, "run", slow)
    monkeypatch.setattr(drv.n, "run", lambda *a, **kw: 0)
    info: dict = {}
    drv.victim({"bin": "/bin/true"}, "/tmp", "v", "1", info)
    assert info == {"rc": 0, "copy_timed_out": True}


def test_vllm_kernels_in_counts_unreadable_databases(tmp_path) -> None:
    drv = _driver("vllm_attach_cycles")
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "broken.db").write_bytes(b"not a database at all, but long enough to be read" * 20)
    assert drv.kernels_in(str(tmp_path)) == (0, 1)


def test_priority_program_is_in_the_shared_build() -> None:
    assert "prio_stream" in shared_programs()

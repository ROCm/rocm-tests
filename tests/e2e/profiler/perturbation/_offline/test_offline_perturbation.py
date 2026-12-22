# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the perturbation and stability sub-area (tests/e2e/profiler/perturbation): case table, known
defects, the oracles applied to recorded driver results, and the node-side driver helpers. No GPU required."""

from __future__ import annotations

import importlib
import json
import os
import pathlib
import re
import sys

import pytest

from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, INFRA_ERROR, PASS, UNSUPPORTED
from tests.e2e.profiler._runner import expected_known, known_key_problems
from tests.e2e.profiler._subarea import SubArea, case_module, shared_programs
from tests.e2e.profiler.perturbation import _util
from tests.e2e.profiler.perturbation._cases import CASES, KNOWN_DEFECTS

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

SUB = pathlib.Path(__file__).resolve().parents[1]
DRIVERS = SUB / "drivers"


def _sub() -> SubArea:
    return SubArea.here(str(SUB / "conftest.py"), known_defects=KNOWN_DEFECTS, stage=("drivers", "workloads"))


def _mod(name: str):
    return importlib.import_module(f"tests.e2e.profiler.perturbation.{name}")


def _keys(v) -> set:
    return {f.known for f in v.findings}


def _node():
    sys.path.insert(0, str(DRIVERS))
    try:
        return importlib.import_module("_node")
    finally:
        sys.path.remove(str(DRIVERS))


def _driver_module(name: str):
    sys.path.insert(0, str(DRIVERS))
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(str(DRIVERS))


# ---------------------------------------------------------------- table


def test_case_table_is_consistent() -> None:
    sub = _sub()
    ids = [c.id for c in CASES]
    assert len(ids) == len(set(ids))
    progs = shared_programs()
    for c in CASES:
        assert c.id.startswith("rpo_")
        assert c.id.split("_")[1].isdigit()
        mod = case_module(c, sub)
        assert callable(mod.run), c.id
        assert set(c.binaries) <= progs, (c.id, set(c.binaries) - progs)
        assert set(c.optional) <= progs, (c.id, set(c.optional) - progs)
        if c.ci == "nightly":
            assert (c.root, c.gpus, c.risky, c.runtime == "soak") == (False, 1, False, False), c.id


def test_counter_oversubscription_case_is_weekly() -> None:
    """rpo_39's per-dispatch counts depend on preemption timing and the board: weekly on a reserved node."""
    assert next(c for c in CASES if c.id == "rpo_39_pmc_oversubscription").ci == "weekly"


def test_every_known_key_of_the_subarea_is_used() -> None:
    src = "\n".join(p.read_text() for p in SUB.glob("_case_*.py"))
    for key in KNOWN_DEFECTS:
        assert f'"{key}"' in src, key


def test_expected_known_keys_come_from_each_case_module() -> None:
    sub = _sub()

    def module_of(c):
        return case_module(c, sub)

    assert known_key_problems(CASES, module_of, sub.known(), sub.conditional()) == []
    exp = {c.id: expected_known(c, module_of(c), sub.known(), sub.conditional()) for c in CASES}
    assert exp["rpo_19_blocking_wait_spin"] == ("blocking_wait_spin",)
    # the soak case tags only the clock-gap defect, which needs a host suspended since boot; 49 also its stop stall
    assert exp["rpo_86_serving_soak_windows"] == ()
    assert exp["rpo_49_tprof_start_stop"] == ("tprof_stop_stall",)
    assert set(KNOWN_DEFECTS) <= set().union(*exp.values())


def test_every_driver_named_by_a_case_exists() -> None:
    for p in SUB.glob("_case_*.py"):
        for script in re.findall(r'"([a-z0-9_]+\.py)"', p.read_text()):
            assert (DRIVERS / script).is_file() or (SUB.parent / "src" / script).is_file(), (p.name, script)


def test_parse_result_takes_the_last_line() -> None:
    out = 'x\nPERTURBATION_RESULT {"a": 1}\nmore\nPERTURBATION_RESULT {"a": 2}\nPROFILER_NODE_RESULT {}\n'
    assert _util.parse_result(out) == {"a": 2}
    assert _util.parse_result("nothing") is None
    assert _util.median([3, 1, 2]) == 2
    assert _util.median([4, 1]) == 2.5
    assert _util.median([]) is None
    assert _util.median([]) is None


def test_opt_app_verdict() -> None:
    assert _util.opt_app_verdict([{}, {}]) is None
    assert _util.opt_app_verdict([{"label": "none", "hipfail": "HIPFAIL x", "unprofiled": True}]).status == INFRA_ERROR
    v = _util.opt_app_verdict([{}, {"label": "pmc", "hipfail": "HIPFAIL x", "noprof_rc": 0}])
    assert v.status == FAIL
    assert not _keys(v) - {None}
    assert _util.opt_app_verdict([{"label": "pmc", "hipfail": "h", "noprof_rc": 3}]).status == INFRA_ERROR


# ---------------------------------------------------------------- oracles


def test_pmc_two_process() -> None:
    m = _mod("_case_pmc_two_process")
    solo = {"a": {"mode": 1216.0}}
    good = {"solo": solo, "pair": {"rc": {"a": 0, "b": 0}}, "pair_a": {"n": 2000}, "pair_b": {"n": 2000}}
    assert m.judge(good).status == PASS
    pre = dict(good, pair_a={"n": 2000, "wrong": 3, "explained": 3})
    v = m.judge(pre)
    assert v.status == PASS
    assert v.reported
    bad = dict(good, pair_a={"n": 2000, "wrong": 887, "unexplained": 887, "xcc_share": 862})
    v = m.judge(bad)
    assert v.status == FAIL
    assert _keys(v) == {"concurrent_counter_sessions"}
    short = dict(good, pair_a={"n": 1500}, pair_b={})
    assert m.judge(short).status == FAIL
    assert _keys(m.judge(short)) == {None}
    assert m.judge({"solo": {"a": {"n": 0}}}).status == FAIL


def test_cu_mask_queue_path() -> None:
    m = _mod("_case_cu_mask_queue_path")
    assert m.mask_cus(304, 8) == 16
    assert m.mask_cus(32, 1) == 4
    assert m.mask_cus(12, 1) == 2
    assert m.mask_cus(80, 6) == 18
    modes = ["none", "kernel", "sys", "hip_runtime", "pmc"]
    env_ok = {f"{mm}.{v}": [10.0, 10.0] if v == "plain" else [40.0, 40.0] for mm in modes for v in ("plain", "hsa")}
    env_ok.update({f"{mm}.roc_global": [40.0, 40.0] for mm in modes})
    res = {"stream": {mm: [4.0, 4.0, 4.0] for mm in modes}, "env": env_ok}
    assert m.judge(res, modes, 16, 304, 8).status == PASS
    lost = json.loads(json.dumps(res))
    for mm in ("sys", "hip_runtime", "pmc"):
        lost["stream"][mm] = [1.0, 1.0, 1.0]
        lost["env"][f"{mm}.roc_global"] = [10.0, 10.0]
    v = m.judge(lost, modes, 16, 304, 8)
    assert v.status == FAIL
    assert _keys(v) == {"queue_replacement_queue_properties"}
    lost["env"]["sys.hsa"] = [10.0, 10.0]
    v = m.judge(lost, modes, 16, 304, 8)
    assert v.status == FAIL
    assert None in _keys(v)
    assert m.judge({"stream": {"none": [None]}}, modes, 16, 304, 8).status == INFRA_ERROR
    assert m.judge({"stream": {"none": [2.0]}}, modes, 16, 304, 8).status == UNSUPPORTED
    small = json.loads(json.dumps(res))
    small["env"]["none.roc_global"] = [None, None]
    v = m.judge(small, modes, 2, 12, 1)
    assert v.status == PASS
    assert "below 32 CUs" in v.evidence["roc_global_not_judged"]


def test_blocking_wait_spin() -> None:
    m = _mod("_case_blocking_wait_spin")
    ok = {
        "none": {"cpu": "5", "thread": "5"},
        "kernel": {"cpu": "105", "thread": "5"},
        "sys": {"cpu": "6", "thread": "6"},
    }
    v = m.judge(ok)
    assert v.status == PASS
    assert v.reported
    spin = dict(ok, sys={"cpu": "101", "thread": "100"})
    v = m.judge(spin)
    assert v.status == FAIL
    assert _keys(v) == {"blocking_wait_spin"}
    old = {"none": {"cpu": "5"}, "kernel": {"cpu": "201"}, "sys": {"cpu": "102"}}
    assert _keys(m.judge(old)) == {"blocking_wait_spin"}
    v = m.judge(dict(ok, sys={}))
    assert v.status == FAIL
    assert _keys(v) == {None}
    assert m.judge({"none": {}}).status == INFRA_ERROR


def test_pmc_idle_clock() -> None:
    m = _mod("_case_pmc_idle_clock")
    modes = ["none", "kernel", "pmc", "pcs"]
    res = {"modes": {"none": {"clk": 2101}, "kernel": {"clk": 2100}, "pmc": {"clk": 131}, "pcs": {"clk": 2101}}}
    v = m.judge(res, modes)
    assert v.status == PASS
    assert v.reported
    assert "pmc" in v.reported[0]
    assert v.metrics["idle_gfx_mhz_pmc"] == 131.0
    assert m.judge({"idle_wait_left": [123]}, modes).status == INFRA_ERROR
    assert m.judge({"modes": {"none": {"clk": None}}}, modes).status == "BLOCKED"


def test_signal_stop() -> None:
    m = _mod("_case_signal_stop")
    ok = {"signals": {"TERM": {"kernels": 9}, "INT": {"kernels": 9}, "KILL": {"kernels": 0}}}
    assert m.judge(ok).status == PASS
    bad = {"signals": {"TERM": {"kernels": 0}, "INT": {"kernels": 9, "hung": True}, "KILL": {"kernels": 0}}}
    v = m.judge(bad)
    assert v.status == FAIL
    assert {f.check for f in v.findings} == {"no_trace", "no_exit"}


def test_pmc_oversubscription() -> None:
    m = _mod("_case_pmc_oversubscription")
    ok = {"rc": 0, "done": True, "dispatches": 3000, "solo_value": 1216, "off_value": 4, "unexplained": 0}
    assert m.judge(ok, "gfx942", 64).status == PASS
    assert m.judge(dict(ok, rc=1)).status == FAIL
    assert m.judge({"dispatches": 0}).status == INFRA_ERROR


def test_pmc_oversubscription_undercount_reported() -> None:
    """Measured on an MI300-class GPU: one unpreempted dispatch of 3,000 read 1,212 of 1,216 waves."""
    m = _mod("_case_pmc_oversubscription")
    un = [{"SQ_WAVES": 1212.0, "SQ_WAVES_SAVED": 0.0, "SQ_WAVES_RESTORED": 0.0}]
    res = {
        "rc": 0,
        "done": True,
        "dispatches": 3000,
        "solo_value": 1216.0,
        "off_value": 39,
        "unexplained": 1,
        "unexplained_values": un,
    }
    v = m.judge(res, "gfx942", 64)
    assert v.status == PASS
    assert v.reported[0].startswith("counter_undercount_unpreempted:")
    assert m.judge(dict(res, unexplained_values=un * 4), "gfx942", 64).status == FAIL  # more than 1 per 1,000
    short8 = [{"SQ_WAVES": 1208.0, "SQ_WAVES_RESTORED": 0.0}]  # two workgroups short
    assert m.judge(dict(res, unexplained_values=short8), "gfx942", 64).status == FAIL
    assert m.judge(res, "gfx1151", 32).status == FAIL  # the gfx9 signature does not apply on RDNA


def test_pmc_oversubscription_neighbour_waves_reported() -> None:
    """Measured on an RDNA APU: 383 unexplained dispatches, all above 2,432 by multiples of 8 waves."""
    m = _mod("_case_pmc_oversubscription")
    un = [{"SQ_WAVES": 2432.0 + e, "SQ_WAVES_RESTORED": 0.0} for e in (8, 128, 296, 512, 1024, 8456)]
    res = {
        "rc": 0,
        "done": True,
        "dispatches": 3000,
        "solo_value": 2432.0,
        "off_value": 941,
        "unexplained": 6,
        "unexplained_values": un,
    }
    v = m.judge(res, "gfx1151", 32)
    assert v.status == PASS
    assert v.reported[0].startswith("counter_neighbour_waves_counted:")
    odd = dict(res, unexplained_values=[*un, {"SQ_WAVES": 2444.0, "SQ_WAVES_RESTORED": 0.0}])
    v = m.judge(odd, "gfx1151", 32)
    assert v.status == FAIL
    assert _keys(v) == {None}
    assert m.judge(dict(res, unexplained_values=[{"SQ_WAVES_RESTORED": 0.0}]), "gfx1151", 32).status == FAIL
    assert m.judge(res, "gfx942", 64).status == FAIL  # the RDNA signature does not apply on gfx9


def test_pending_commands() -> None:
    m = _mod("_case_pending_commands")
    ok = {k: {"rc": 0, "kernels": 20000} for k in ("sys", "hip_runtime", "legacy")}
    assert m.judge(ok).status == PASS
    assert m.judge(dict(ok, legacy={"rc": 0, "kernels": 19999})).status == FAIL


def test_fork_child_exit() -> None:
    m = _mod("_case_fork_child_exit")
    steps = {
        f"{a}_{mm}": {"rc": 0, "wall": 3, "output": 1, "dup": 0}
        for a in ("shell", "python")
        for mm in ("kernel", "sys", "pmc")
    }
    assert m.judge({"klog": True, "steps": steps}).status == PASS
    dup = json.loads(json.dumps(steps))
    dup["shell_sys"]["dup"] = 1
    v = m.judge({"klog": True, "steps": dup})
    assert v.status == FAIL
    assert _keys(v) == {"kfd_duplicate_process_registration"}
    hung = json.loads(json.dumps(steps))
    hung["python_pmc"] = {"rc": 124, "wall": 60, "output": 0, "dup": 0}
    v = m.judge({"klog": True, "steps": hung})
    assert v.status == FAIL
    assert v.findings[0].check == "hung"
    assert _keys(v) == {None}
    skip = json.loads(json.dumps(steps))
    skip["shell_sys"] = {"skipped": "risky"}
    v = m.judge({"klog": False, "steps": skip}, "rpo_94_fork_child_exit")
    assert v.status == PASS
    assert "ROCM_TEST_PROFILER_ALLOW_RISKY=rpo_94_fork_child_exit" in v.reported[0]


def test_fork_child_exit_reports_other_processes_duplicate_lines() -> None:
    m = _mod("_case_fork_child_exit")
    steps = {
        f"{a}_{mm}": {"rc": 0, "wall": 3, "output": 1, "dup": 0, "dup_other": 0}
        for a in ("shell", "python")
        for mm in ("kernel", "sys", "pmc")
    }
    steps["shell_pmc"]["dup_other"] = 2
    v = m.judge({"klog": True, "steps": steps})
    assert v.status == PASS
    assert v.evidence["kfd_duplicate_registration_other_processes"] == "shell_pmc:2"
    assert "another job" in v.reported[0]
    v = m.judge({"klog": True, "child_pidns": True, "steps": steps})
    assert "container pid namespace" in v.reported[0]


def test_fork_child_exit_driver_attributes_lines_to_its_own_session(tmp_path) -> None:
    sys.path.insert(0, str(DRIVERS))
    try:
        drv = importlib.import_module("fork_child_exit")
    finally:
        sys.path.remove(str(DRIVERS))
    line = "[ 9.1] sysfs: cannot create duplicate filename '/devices/virtual/kfd/kfd/proc/{}'"
    lines = [line.format(41), line.format(42), "[ 9.2] Creating procfs pid directory failed", line.format(99)]
    assert drv.split_dup(lines, {41, 42, 50}) == (2, 1)
    assert drv.split_dup(lines, set()) == (0, 3)
    rc, pids = drv.run_tracked(["sh", "-c", "sleep 0.3 & sleep 0.3; wait"], str(tmp_path / "x.log"), 30)
    assert rc == 0
    assert len(pids) >= 3  # the shell and its two sleeps
    assert os.getpid() not in pids


# ---------------------------------------------------------------- node-side helpers


def test_node_records_and_counter(tmp_path) -> None:
    n = _node()
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x_kernel_trace.csv").write_text("Kernel_Name,Dispatch_Id\nk,1\nk,2\n")
    (tmp_path / "a" / "x_counter_collection.csv").write_text(
        "Dispatch_Id,Kernel_Name,Counter_Name,Counter_Value\n"
        "1,fixed_waves<0>,SQ_WAVES,1216\n2,fixed_waves<0>,SQ_WAVES,1216\n3,fixed_waves<0>,SQ_WAVES,1300\n"
        "3,fixed_waves<0>,SQ_WAVES_RESTORED,84\n"
    )
    r = n.records(tmp_path / "a")
    assert r["csv"]["kernel"] == 2
    assert r["csv"]["counter_rows"] == 4
    assert r["csv"]["counter_dispatches"] == 3
    c = n.counter(tmp_path / "a", "SQ_WAVES", "fixed_waves<0>")
    assert c["n"] == 3
    assert c["mode"] == 1216.0
    assert c["off_mode"] == 1
    pd = n.per_dispatch(tmp_path / "a", ("SQ_WAVES", "SQ_WAVES_RESTORED"))
    assert any(v.get("SQ_WAVES_RESTORED") == 84.0 for v in pd.values())
    assert n.field("EVWAIT cpu_pct=5.0 wait_thread_cpu_pct=4.0", "cpu_pct") == "5.0"
    assert n.median([5, 1, 3, 2]) == 2.5
    assert n.median([None]) is None


def test_node_hang_stacks(tmp_path) -> None:
    n = _node()
    log = tmp_path / "sys.1.log"
    log.write_text("")
    assert n.hang_stacks(log)["class"] == "no_stack"
    (tmp_path / "sys.1.pid10.stack.txt").write_text("==== pid 10 ====\nstack not captured: gdb not installed\n")
    hs = n.hang_stacks(log)
    assert (hs["class"], hs["detail"]) == ("no_stack", "no thread stacks (gdb not installed)")
    (tmp_path / "sys.1.pid10.stack.txt").write_text(
        "Thread 2 (LWP 11):\n#0 __lll_lock_wait ()\n#1 pthread_mutex_lock ()\n#2 amd::Monitor::lock ()\n"
        "#3 rocr::core::Runtime::AsyncEventsLoop ()\n"
        "Thread 1 (LWP 10):\n#0 ioctl ()\n#1 hipStreamCreate ()\n"
    )
    assert n.hang_stacks(log)["class"] == "async_callback_deadlock"


def test_pcs_two_settings() -> None:
    m = _mod("_case_pcs_two_settings")
    same_ok = {"ra": 0, "sa": 50, "rb": 1, "sb": 0, "overlapped": True, "msg": "already_active_session", "opt_app": []}
    assert m.judge({"same": same_ok}).status == PASS
    generic_line = (
        "E1024 20:56:06.173967 20655 tool.cpp:2569] Given PC sampling configuration is not supported on any of the "
        "agents.See supported configurations with 'rocprofv3-avail info --pc-sampling'"
    )
    generic = dict(
        same_ok, msg="Given_PC_sampling_configuration_is_not_supported_on_any_of_the_agents", b_tail=generic_line
    )
    other_bad = {
        "ra": 0,
        "sa": 50,
        "rb": 1,
        "sb": 0,
        "overlapped": True,
        "msg": "x",
        "opt_app": [],
        "b_tail": generic_line,
    }
    v = m.judge({"same": generic, "other": other_bad})
    assert v.status == FAIL
    assert _keys(v) == {"pcs_second_session_message", "pcs_session_on_hidden_gpu"}
    silent = dict(same_ok, msg="")
    assert None in _keys(m.judge({"same": silent}))
    assert m.judge({"same": dict(same_ok, overlapped=False)}).status == INFRA_ERROR
    assert m.judge({"same": {"first_ended_early": True}}).status == INFRA_ERROR
    v = m.judge({"same": dict(same_ok, ra=134)})
    assert v.findings[0].check == "first_process_disturbed"


def test_basic_gpu_probe_and_ptl() -> None:
    g = _mod("_case_basic_gpu_probe")
    assert g.judge({"default": {"rc": 0, "errors": 0}, "devq0": {"rc": 0, "errors": 0}}).status == PASS
    assert g.judge({"default": {"rc": 0, "errors": 1}, "devq0": {"rc": 0, "errors": 0}}).status == FAIL
    # judged at session level: the probe the area ran before the session's first case counts too
    good = {"default": {"rc": 0, "errors": 0}, "devq0": {"rc": 0, "errors": 0}}
    v = g.judge(good, {"default": {"rc": 1, "errors": 0}, "devq0": {"rc": 0, "errors": 0}, "first_case": "x"})
    assert (v.status, [f.where for f in v.findings]) == (FAIL, ["session_start:default"])
    assert g.judge(good, dict(good, first_case="x")).evidence["session_probe"]["first_case"] == "x"
    p = _mod("_case_ptl_state_pmc")
    assert p.judge({"no_ptl": True, "path": "/x"}).status == UNSUPPORTED
    assert p.judge({"idle_wait_left": [5]}).status == INFRA_ERROR
    ok = {"before": "enable=1/format=a", "pmc_after": "enable=1/format=a"}
    assert p.judge(ok).status == PASS
    assert p.judge(dict(ok, devcnt_before="enable=1/format=a", devcnt_after="enable=0/format=a")).status == FAIL
    assert p.judge(dict(ok, pmc_after="enable=0/format=a")).status == FAIL


def test_kfd_process_visibility() -> None:
    m = _mod("_case_kfd_process_visibility")
    assert m.judge({"skip": "needs Linux 6.17"}).status == UNSUPPORTED
    v = m.judge({"skip_risky": "kernel x"}, "rpo_97_kfd_process_visibility")
    assert v.status == UNSUPPORTED
    assert "ROCM_TEST_PROFILER_ALLOW_RISKY=rpo_97_kfd_process_visibility" in v.reason
    ok = {"ready": True, "rc": 0, "wrong": "0", "sysfs": True, "smi": True}
    runs = [dict(ok, case=c) for _ in range(3) for c in ("race", "control")]
    assert m.judge({"amd_smi": True, "klog": True, "runs": runs}).status == PASS
    miss = [dict(r, sysfs=False, smi=False) if r["case"] == "race" else r for r in runs]
    v = m.judge({"amd_smi": True, "klog": True, "runs": miss})
    assert v.status == FAIL
    assert _keys(v) == {"kfd_duplicate_process_registration"}
    ctl = [dict(r, sysfs=False) if r["case"] == "control" else r for r in runs]
    assert m.judge({"amd_smi": True, "runs": ctl}).status == INFRA_ERROR
    smi_ctl = [dict(r, smi=False) for r in runs]
    v = m.judge({"amd_smi": True, "runs": smi_ctl})
    assert v.status == PASS
    assert v.evidence["race_missing_from_amd_smi"].startswith("not_judged")
    bad = [dict(r, wrong="5") if r["case"] == "race" else r for r in runs]
    assert _keys(m.judge({"amd_smi": True, "runs": bad})) == {None}


def test_pcs_attach_recovery() -> None:
    m = _mod("_case_pcs_attach_recovery")
    cyc = [{"samples": 100, "after": 10.5, "alive": True}] * 10
    assert m.judge({"base": 10.0, "cycles": cyc}).status == PASS
    v = m.judge(
        {"base": 10.0, "cycles": [{"samples": 0, "after": 13.0, "alive": True}, {"samples": 9, "alive": False}]}
    )
    assert {f.check for f in v.findings} == {"no_samples", "slow", "slow_after_detach", "target_died"}
    # one cycle 20% slow among ten at 10.5: median within 10%, worst within 25%: PASS
    cyc2 = [{"samples": 100, "after": 10.5, "alive": True}] * 9 + [{"samples": 100, "after": 12.0, "alive": True}]
    assert m.judge({"base": 10.0, "cycles": cyc2}).status == PASS
    assert m.judge({"base": None}).status == INFRA_ERROR


def test_mqd_restored() -> None:
    m = _mod("_case_mqd_restored")
    ok = {
        "n0": 4,
        "n1": 4,
        "n0p": 4,
        "n2": 4,
        "d1": "none",
        "d2": "none",
        "ob_w": 0,
        "ob_n": 300,
        "oa_w": 0,
        "oa_n": 300,
        "pmc_rows": 10,
        "pcs_samples": 10,
    }
    assert m.judge(ok).status == PASS
    perfcount_left_set = dict(ok, d1="q0.compute_perfcount_enable:00000000->00000001", oa_w=300)
    v = m.judge(perfcount_left_set)
    assert v.status == FAIL
    assert _keys(v) == {"pmc_detach_leaves_perfcount"}
    mixed = dict(perfcount_left_set, d2="q1.se1:ffffffff->0000ffff")
    assert _keys(m.judge(mixed)) == {"pmc_detach_leaves_perfcount", None}
    assert m.judge(dict(ok, n0=0)).status == "BLOCKED"
    assert m.judge(dict(ok, ob_w=3)).status == INFRA_ERROR
    assert m.judge(dict(ok, pcs_samples=0)).findings[0].check == "attach_session_collected_nothing"
    assert _keys(m.judge(dict(ok, oa_w=5))) == {None}


def test_att_with_debugger() -> None:
    m = _mod("_case_att_with_debugger")
    assert m.judge({"gdb_rc": 0, "att_files": 8, "gdb": "  1 AMDGPU Agent (GPUID 1)\n"}).status == PASS
    v = m.judge({"gdb_rc": 1, "att_files": 8, "gdb": "Attaching to process 5\namd-dbgapi: thread trace is active\n"})
    assert v.status == PASS
    assert "refusal" in v.evidence
    v = m.judge({"gdb_rc": 1, "att_files": 8, "gdb": "Attaching to process 5\nNo agents are currently active.\n"})
    assert v.findings[0].check == "debugger_silently_sees_nothing"
    assert m.judge({"gdb_rc": 127, "att_files": 8, "gdb": ""}).status == INFRA_ERROR
    assert m.judge({"gdb_rc": 0, "att_files": 0, "gdb": "AMDGPU Agent"}).findings[0].check == "no_thread_trace"


def test_att_with_debugger_without_ptrace_is_not_applicable() -> None:
    m = _mod("_case_att_with_debugger")
    gdb = (
        "Python initialization failed: failed to get the Python codec of the filesystem encoding\n"
        "warning: the /proc/sys/kernel/yama/ptrace_scope setting of 1 might prevent attaching, see 'man 2 ptrace'\n"
        "ptrace: Operation not permitted.\nNo agents are currently active.\n"
    )
    v = m.judge({"gdb_rc": 0, "target_rc": 0, "att_files": 32, "gdb": gdb})
    assert v.status == UNSUPPORTED
    assert v.reason == m.NO_PTRACE
    assert m.judge({"gdb_rc": 0, "att_files": 32, "gdb": gdb + "  1 AMDGPU Agent (GPUID 1)\n"}).status == PASS
    assert m.judge({"gdb_rc": 0, "att_files": 0, "gdb": gdb}).findings[0].check == "no_thread_trace"


def test_pmc_pcs_one_process() -> None:
    m = _mod("_case_pmc_pcs_one_process")
    v = m.judge({"rc": 0, "hung": False, "faults": 0, "counter": {"n": 2000, "off_mode": 0}, "msg": ""})
    assert v.status == PASS
    assert v.reported  # accepted although documented unsupported: reported, not judged
    refusal = "[rocprofv3] Fatal error: PC sampling and --pmc cannot be combined"
    assert m.judge({"rc": 1, "hung": False, "faults": 0, "counter": {"n": 0}, "tail": refusal}).status == PASS
    assert m.judge({"rc": 124, "hung": True, "faults": None, "counter": {}, "msg": ""}).status == FAIL
    assert m.judge({"rc": 0, "hung": False, "faults": 2, "counter": {"off_mode": 0}, "msg": ""}).status == FAIL
    assert m.judge({"rc": 0, "hung": False, "faults": 0, "counter": {"n": 0}, "msg": ""}).status == FAIL


def _ss_steps(cycle=None, base=2.0, jitter=0.0, r=1):
    """steps_ms of one start/stop process: 20 baseline steps, then 20 cycles of 16 steps (5 before the start, 3
    profiled, 3 recovery, 5 measured); cycle: the 16 step times of every cycle (default: all *base*)."""
    cyc = list(cycle) if cycle else [base] * 16
    f = 1 + jitter * (r % 3 - 1)
    return ",".join(f"{v * f:.4f}" for v in [base] * 20 + cyc * 20)


def test_tprof_start_stop() -> None:
    """49: the area's window rules per cycle against the control processes' same steps."""
    m = _mod("_case_tprof_start_stop")

    def line(kind, end, empty=0, stop="25.0", steps=None, r=1):
        return (
            f"SS mode={kind} base_ms=2.0 end_ms={end} median_after_stop_pct=1.0 worst_after_stop_pct=3.0 "
            f"empty_windows={empty} stop_ms={stop} burst_ms=0.0 steps_ms={steps or _ss_steps(r=r, jitter=0.001)}"
        )

    prof_ok = [2.0] * 5 + [2.6, 2.2, 3.2] + [2.0] * 8
    runs = []
    for r in (1, 2, 3):
        for k, e in (("prof", "2.0"), ("ctrl", "2.0"), ("prof_read", "3.2"), ("ctrl_burst", "3.2")):
            st = _ss_steps(prof_ok, r=r, jitter=0.001) if k == "prof" else None
            runs.append({"run": r, "kind": k, "rc": 0, "hung": False, "line": line(k, e, steps=st, r=r)})
    v = m.judge({"runs": runs})
    assert v.status == PASS, v.reason or v.findings
    assert v.evidence["read_after_stop_pct"] == 60.0
    assert v.evidence["recovery_steps"] == 0
    # the recovery steps and the measured steps stay 10% slower: no recovery, and the measured steps over 1%
    slow_cyc = [2.0] * 5 + [2.6, 2.2, 3.2] + [2.2] * 8
    slow = [
        (
            dict(x, line=line("prof", "2.2", steps=_ss_steps(slow_cyc, r=x["run"], jitter=0.001)))
            if x["kind"] == "prof"
            else x
        )
        for x in runs
    ]
    checks = {f.where for f in m.judge({"runs": slow}).findings}
    assert {"recovery", "measured_steps_after_recovery"} <= checks
    # a stop step five times the median step: stall
    stall_cyc = [2.0] * 5 + [2.6, 2.2, 10.0] + [2.0] * 8
    st = [
        (
            dict(x, line=line("prof", "2.0", steps=_ss_steps(stall_cyc, r=x["run"], jitter=0.001)))
            if x["kind"] == "prof"
            else x
        )
        for x in runs
    ]
    assert "stall" in {f.where for f in m.judge({"runs": st}).findings}
    # profiled processes on the faster of two speed levels (3% faster at every step): judged on their own level, so a
    # level difference neither passes a slowdown nor fails a clean run
    fast = 2.0 * 0.97

    def with_prof(cyc, base):
        return [
            (
                dict(x, line=line("prof", "2.0", steps=_ss_steps(cyc, base=base, r=x["run"], jitter=0.001)))
                if x["kind"] == "prof"
                else x
            )
            for x in runs
        ]

    clean = with_prof([fast] * 5 + [2.6, 2.2, 3.2] + [fast] * 8, fast)
    assert m.judge({"runs": clean}).status == PASS
    hidden = with_prof([fast] * 5 + [2.6, 2.2, 3.2] + [fast * 1.02] * 8, fast)  # 2% slower after every window
    v = m.judge({"runs": hidden})
    assert v.status == FAIL
    assert {"recovery", "measured_steps_after_recovery"} <= {f.where for f in v.findings}
    assert m.normalise([4.0] * 20 + ([4.0] * 5 + [8.0] * 11) * 20)[20:26] == [1.0] * 5 + [2.0]
    # the controls fail the recovery rule against each other: INCONCLUSIVE even when the profiled jobs seem to recover
    noisy = [
        (
            dict(
                x,
                line=line(
                    "ctrl", "2.0", steps=_ss_steps([2.0] * 8 + [2.0 * (1.1 if x["run"] < 3 else 1.0)] * 8, r=x["run"])
                ),
            )
            if x["kind"] == "ctrl"
            else x
        )
        for x in clean
    ]
    v = m.judge({"runs": noisy})
    assert v.status != PASS
    assert v.evidence["recovery_self_steps"] > 3
    empty = [dict(x, line=line("prof", "2.0", empty=20)) if x["kind"] == "prof" else x for x in runs]
    assert _keys(m.judge({"runs": empty})) == {None}
    assert _keys(m.judge({"runs": empty}, clock_gap_s=30.0)) == {"kineto_clock_gap"}
    assert m.judge({"runs": [{"run": 1, "kind": "prof", "hung": True}]}).findings[0].check == "hang"
    assert m.judge({"runs": [{"run": 1, "kind": "ctrl", "rc": 1, "line": ""}]}).status == INFRA_ERROR


def test_tprof_queue_priority() -> None:
    m = _mod("_case_tprof_queue_priority")
    a = "queues=3 priorities=1:0/1:0/2:15 raised=1"
    assert m.judge({"off": a, "on": a}).status == PASS
    assert m.judge({"off": a, "on": "queues=4 priorities=1:0/1:0/1:0/2:15 raised=1"}).status == FAIL
    assert m.judge({"off": "queues=0 priorities= raised=0", "on": ""}).status == UNSUPPORTED
    assert m.judge({"off": "queues=2 priorities=1:0/1:0 raised=0", "on": ""}).status == INFRA_ERROR


def test_device_counter_lock_victim() -> None:
    m = _mod("_case_device_counter_lock_victim")

    def cyc(a, b):
        return {"session_started": True, "alone": [a] * 5, "with": [b] * 5, "hipfail": ""}

    ok = {"cycles": [cyc(10, 9.5), cyc(10, 10.5), cyc(10, 9.75)], "opt_app": [{}, {}, {}]}
    v = m.judge(ok)
    assert v.status == PASS
    assert v.evidence["slowdown_pct_per_cycle"] == [-5.0, 5.0, -2.5]
    slow = {"cycles": [cyc(10, 11), cyc(10, 11), cyc(10, 10.5)], "opt_app": [{}, {}, {}]}
    assert m.judge(slow).status == FAIL
    mixed = {"cycles": [cyc(10, 11), cyc(10, 9), cyc(10, 11)], "opt_app": [{}, {}, {}]}
    assert m.judge(mixed).status == "INCONCLUSIVE"
    assert m.judge({"idle_wait_left": [3]}).status == INFRA_ERROR
    assert m.judge({"cycles": [{"session_started": False}], "opt_app": [{}]}).status == INFRA_ERROR


def test_priority_under_sys_trace() -> None:
    m = _mod("_case_priority_under_sys_trace")
    hi = "queues=3 priorities=1:0/1:0/2:15 raised=1"
    run = {"ready": True, "rc": 0, "mqds": hi, "tail": "DONE launched=10"}
    base = {"bare": run, "sys": run, "warnings": 0}
    assert m.judge(base).status == PASS
    lost = dict(base, sys=dict(run, mqds="queues=3 priorities=1:0/1:0/1:0 raised=0"), warnings=2)
    v = m.judge(lost)
    assert v.status == FAIL
    assert _keys(v) == {"queue_replacement_queue_properties"}
    # lost priority without the queue-replacement warning, or a crash with the warning: new
    assert _keys(m.judge(dict(lost, warnings=0))) == {None}
    assert _keys(m.judge(dict(base, sys=dict(run, rc=139), warnings=2))) == {None}
    assert m.judge(dict(base, sys=dict(run, ready=False, rc=134))).status == FAIL
    assert m.judge(dict(base, bare=dict(run, mqds="queues=0 priorities= raised=0"))).status == UNSUPPORTED
    assert m.judge(dict(base, bare=dict(run, mqds="queues=3 priorities=1:0/1:0/1:0 raised=0"))).status == INFRA_ERROR
    assert m.judge(dict(base, bare=dict(run, rc=1))).status == INFRA_ERROR
    assert m.judge(dict(base, sys=dict(run, mqds="unreadable"))).status == "BLOCKED"


def test_pcs_neighbour_buslocks() -> None:
    m = _mod("_case_pcs_neighbour_buslocks")

    def pairs(with_, alone=(1.0, 2.0), bl=10, n=5, other=0, running=True, spread=0.0):
        return [
            {
                "alone": [alone[0] * (1 + spread * (k % 2)), alone[1]],
                "with": None if with_ is None else list(with_),
                "buslocks": bl,
                "running_at_end": running,
                "agg_rc": None if running else 134,
                "other_gpu_processes": other,
            }
            for k in range(n)
        ]

    def res(host, stoch=None):
        meth = {"host_trap": {"pairs": host, "hipfail": "", "agg_check": {}}}
        meth["stochastic"] = {"pairs": stoch or pairs((1.02, 2.0)), "hipfail": "", "agg_check": {}}
        return {"opt_app": [{}], "buslocks_idle": 0, "stochastic_interval": "1048576", "methods": meth}

    v = m.judge(res(pairs((1.02, 2.0))))
    assert v.status == PASS
    assert v.checked == {"pcs_neighbour_bus_locks"}
    # recorded MI325X run: +307% / +294% with 1.07 M bus locks per 3 s (0 idle): the known defect by its signature
    v = m.judge(res(pairs((4.07, 7.89), bl=1068480)))
    assert v.status == FAIL
    assert _keys(v) == {"pcs_neighbour_bus_locks"}
    # the same slowdown without the bus-lock signature is new
    assert _keys(m.judge(res(pairs((4.07, 7.89), bl=12)))) == {None}
    # within the victim's own spread alone: INCONCLUSIVE; another GPU process on the node: INCONCLUSIVE
    assert m.judge(res(pairs((1.1, 2.0), spread=0.2))).status == INCONCLUSIVE
    assert m.judge(res(pairs((4.07, 7.89), bl=1068480, other=1))).status == INCONCLUSIVE
    # pairs with other GPU processes are left out while at least 3 clean ones remain (2026-12-11 MI325X run:
    # other processes in 1 and 2 of 5 pairs, slowdown +211..+287% with about 1 M bus locks per 3 s)
    mixed = pairs((3.35, 6.7), bl=1000000)
    mixed[0]["other_gpu_processes"] = 2
    mixed[2]["other_gpu_processes"] = 2
    v = m.judge(res(mixed, mixed))
    assert _keys(v) == {"pcs_neighbour_bus_locks"}
    assert v.evidence["pairs_with_other_gpu_processes_pc_sampling"] == 2
    # the sampled neighbour crashed or never started: a new failure, not a PASS
    v = m.judge(res(pairs((1.0, 2.0), running=False)))
    assert [(f.check, f.known) for f in v.findings] == [("sampled_neighbour_ended_early", None)]
    assert m.judge(res(pairs(None, running=False))).findings[0].check == "sampled_neighbour_ended_early"
    r = res(pairs((1.02, 2.0)))
    r["methods"]["host_trap"]["hipfail"] = "HIPFAIL step=x"
    assert _keys(m.judge(r)) == {None}
    # a child pid namespace cannot count other GPU processes: reported
    v = m.judge(res(pairs((1.02, 2.0), other=None)))
    assert v.status == PASS
    assert "not counted" in v.reported[0]


def test_stream_deadlock() -> None:
    m = _mod("_case_stream_deadlock")

    def runs(**hang):
        out = []
        for mode, count in (("none", 2), ("kernel", 2), ("sys", 3), ("hip_runtime", 3), ("sys_keep", 2)):
            for r in range(1, count + 1):
                st = hang.get(f"{mode}{r}")
                out.append(
                    {
                        "mode": mode,
                        "run": r,
                        "rc": 124 if st else 0,
                        "hung": bool(st),
                        "done": not st,
                        "stacks": st,
                        "detail": "d",
                    }
                )
        return {"runs": out}

    assert m.judge(runs()).status == PASS
    v = m.judge(runs(sys1="async_callback_deadlock", sys2="no_stack"))
    assert v.status == FAIL
    assert _keys(v) == {"stream_cycle_deadlock"}
    assert None in _keys(m.judge(runs(sys1="other_stack")))
    assert _keys(m.judge(runs(hip_runtime1="no_stack"))) == {None}
    assert m.judge(runs(none1="no_stack")).status == INFRA_ERROR
    exits = runs()
    exits["runs"][4]["done"] = False
    assert m.judge(exits).findings[0].check == "runs_exit_without_DONE_under_profiler"


def test_pcs_stop_under_preemption() -> None:
    m = _mod("_case_pcs_stop_under_preemption")
    assert m.judge({"runs": 20, "hangs": 0, "faults": 0, "opt_app": []}).status == PASS
    assert m.judge({"runs": 20, "hangs": 0, "faults": None, "opt_app": []}).status == PASS
    assert m.judge({"runs": 20, "hangs": 1, "faults": 0, "opt_app": []}).status == FAIL
    assert m.judge({"runs": 20, "hangs": 0, "faults": 3, "opt_app": []}).status == FAIL


def test_concurrent_collectives() -> None:
    m = _mod("_case_concurrent_collectives")

    def r(ms, rc=0, kernels=8 * 30 * 400, api=8 * 30 * 1600, rnd=0):
        line = f"DDP world=8 step_median_ms_max_rank={ms} step_median_ms_min_rank=1.0"
        run = {"round": rnd, "rc": rc, "line": line, "steps_per_rank": 30}
        return {**run, "kernels_all_ranks": kernels, "api_all_ranks": api}

    from tests.e2e.profiler._reference_cost import Reference

    # measured references (the area's _reference_cost): kernel+RCCL 2.4 us per dispatch (HIP calls not traced), system
    # trace 1.0 us per dispatch and 0.5 us per traced API call; 400 kernels and 1,600 API records per rank per step
    refs = {"kernel_rccl": Reference(dispatch_us=2.4, call_us=0.0), "sys": Reference(dispatch_us=1.0, call_us=0.5)}

    def res(none, kr, sys_, **kw):
        out = {"none": [r(x, kernels=None, api=None) for x in none], "kernel_rccl": [r(x) for x in kr]}
        return {**out, "sys": [r(x) for x in sys_], **kw}

    # allowed: kernel+RCCL 2 x 400 x 2.4 us = 1.92 ms; system 2 x (400 x 1.0 + 1,600 x 0.5) us = 2.4 ms
    v = m.judge(res([8.0, 8.1, 8.05], [9.78, 9.8, 9.7], [10.0, 10.3, 10.4]), 8, refs)
    assert v.status == PASS
    assert v.evidence["kernels_per_step_sys"] == 400.0
    assert v.evidence["api_records_per_step_sys"] == 1600.0
    assert v.evidence["allowed_ms_sys"] == 2.4
    assert [x.split(":")[0] for x in v.reported] == ["kernel_rccl", "sys"]  # over the 15% tier: reported
    v = m.judge(res([8.0, 8.1, 8.05], [9.78, 9.8, 9.7], [11.0, 11.0, 11.0]), 8, refs)
    assert [f.check for f in v.findings] == ["step_cost_above_the_measured_reference"]  # sys: +2.95 ms
    # above the reference only within the unprofiled spread: INCONCLUSIVE
    assert m.judge(res([8.0, 9.0, 12.0], [9.0, 9.0, 9.0], [12.0, 12.0, 12.0]), 8, refs).status == INCONCLUSIVE
    # failures: unprofiled run or unprofiled reference loop INFRA_ERROR; profiled run failed, no kernel records,
    # reference loop failed under the profiler: new
    bad = res([8.0, 8.0, 8.0], [9.0, 9.0, 9.0], [9.0, 9.0, 9.0])
    assert m.judge(dict(bad, none=[r(8.0, rc=1)]), 8, refs).status == INFRA_ERROR
    assert m.judge(bad, 8, {**refs, "sys": Reference(problem="loop failed without a profiler")}).status == INFRA_ERROR
    assert m.judge(dict(bad, sys=[r(9.0, rc=134)]), 8, refs).findings[0].check == "torchrun_job_failed"
    assert m.judge(dict(bad, sys=[r(9.0, kernels=0)]), 8, refs).findings[0].check == "no_kernel_records"
    v = m.judge(bad, 8, {**refs, "sys": Reference(problem="crashed under the profiler", profiled_failed=True)})
    assert [f.check for f in v.findings] == ["reference_loop_failed_under_the_profiler"]
    # a reference loop where the profiler adds no measurable time: that mode is not judged
    flat = Reference(problem="the profiler adds no measurable time per launch", unmeasurable=True)
    v = m.judge(bad, 8, {**refs, "sys": flat})
    assert v.status == INCONCLUSIVE
    assert "not judged: sys" in v.reason
    # the driver rotates the mode order each round and counts records inside the timed steps (ddp_bench's span)
    drv = _driver_module("concurrent_collectives")
    assert drv.STEPS == 30
    order = [[x[0] for x in rnd] for rnd in drv.order(3)]
    assert order == [["none", "kernel_rccl", "sys"], ["kernel_rccl", "sys", "none"], ["sys", "none", "kernel_rccl"]]


def test_attach_ready_collectives() -> None:
    m = _mod("_case_attach_ready_collectives")
    assert m.judge({"ready": 0, "plain": 0}, 8).status == PASS
    assert m.judge({"ready": 3, "plain": 0}, 8).status == FAIL
    assert m.judge({"ready": 3, "plain": 1}, 8).status == INFRA_ERROR


def test_site_counter_daemon() -> None:
    m = _mod("_case_site_counter_daemon")
    e = 8 * 4000 * 1216

    def row(mode, total, wrong=0, r=1, **kw):
        return {
            "mode": mode,
            "run": r,
            "total": total,
            "expected_waves": e,
            "daemon_rc": 0,
            "users_failed": 0,
            "user_dispatches": 0 if mode == "plain" else 32000,
            "user_wrong_dispatches": wrong,
            **kw,
        }

    ok = {"rows": [row("plain", e), row("pmc", e), row("pmc_alone", None)]}
    assert m.judge(ok).status == PASS
    blind = {"rows": [row("plain", e), row("pmc", 2432), row("pmc_alone", None)]}
    v = m.judge(blind)
    assert v.status == FAIL
    assert _keys(v) == {"concurrent_counter_sessions"}
    loud = {"rows": [row("plain", e), row("pmc", 2432, conflict_lines=1), row("pmc_alone", None)]}
    assert m.judge(loud).status == PASS
    high = {"rows": [row("plain", e), row("pmc", 2 * e), row("pmc_alone", None)]}
    assert _keys(m.judge(high)) == {None}
    zero = {
        "rows": [
            row("plain", 0, pl_warning=["dcn_plain_r1/daemon.log", 23, "auto", "W ... 'auto' ..."]),
            row("pmc", 0),
            row("pmc_alone", None),
        ]
    }
    pl = {"level": "auto", "perf_level_needed": "1", "kfd_profiler": "none"}
    assert m.judge(zero, rdna=True, pl=pl).status == UNSUPPORTED
    nowarn = {"rows": [row("plain", 0), row("pmc", 0), row("pmc_alone", None)]}
    assert m.judge(nowarn, rdna=True, pl=pl).findings[0].check == "documented_perf_level_warning_missing"
    assert m.judge(nowarn).status == INFRA_ERROR
    assert m.judge({"idle_wait_left": [1]}).status == INFRA_ERROR


def test_ckpt_flight_recorder() -> None:
    m = _mod("_case_ckpt_flight_recorder")
    ck = {
        "rc": 0,
        "line": "CKPT world=8 steps=60 step_ms_median=100.0 ckpt_step_ms_median=150.0 saves=2 finite=True",
        "saves_on_disk": 2,
        "ranks_with_kernels": 8,
    }
    res = {
        "ck_none": ck,
        "ck_kernel": ck,
        "ck_tprof": ck,
        "traces": "TRACES files=8 files_with_kernels=8 kernels=900 bytes=1 unreadable=0 per_file=1",
        "hang_none": {"wall_s": 120, "fr_dumps": 7},
        "hang_kernel": {"wall_s": 130, "fr_dumps": 7, "ranks_with_kernels": 8},
    }
    assert m.judge(res, 8).status == PASS
    no_tp = dict(res, traces="TRACES files=8 files_with_kernels=0 kernels=0 bytes=1 unreadable=0 per_file=0")
    assert _keys(m.judge(no_tp, 8)) == {None}
    assert _keys(m.judge(no_tp, 8, clock_gap_s=40.0)) == {"kineto_clock_gap"}
    unread = dict(res, traces="TRACES files=8 files_with_kernels=6 kernels=1 bytes=1 unreadable=2 per_file=1")
    assert m.judge(unread, 8).status == "INCONCLUSIVE"
    assert m.judge(dict(res, hang_none={"wall_s": 100, "fr_dumps": 0}), 8).status == INFRA_ERROR
    stuck = dict(res, hang_kernel={"wall_s": 900, "fr_dumps": 0, "ranks_with_kernels": 8})
    assert {f.check for f in m.judge(stuck, 8).findings} == {"job_did_not_end_in_600s", "flight_recorder_dumps"}


def test_large_solver_counters() -> None:
    m = _mod("_case_large_solver_counters")
    assert m.lu_order(256 << 30, 304) == 100000
    assert m.lu_order(16 << 30, 304) == 25000
    assert m.scaled(20000, 2000, 0.3333, 32) < 20000
    good = {"pmc": "SOLVER getrf_s=10 syevd_s=5 resid=1e-14 info=0,0", "dispatches": 1000, "covered": 1000}
    res = {
        "none": {"rcs": {"0": 0, "1": 0}, "wall_s": 34},
        "pmc": {"rcs": {"0": 0, "1": 0}, "wall_s": 70},
        "gpus": {"0": good, "1": dict(good, covered=872)},
    }
    v = m.judge(res, {"ranks": 2})
    assert v.status == PASS
    assert v.reported  # missing counter rows reported, not judged
    bad = json.loads(json.dumps(res))
    bad["gpus"]["1"]["pmc"] = "SOLVER resid=1e-3 info=0,1"
    assert {f.check for f in m.judge(bad, {}).findings} == {"info", "resid"}
    assert m.judge({"none": {"rcs": {"0": 1}, "wall_s": 3}}, {}).status == INFRA_ERROR


def test_vllm_helpers() -> None:
    c = _mod("_vllm_ctl")
    assert c.parse_tp("noise\n2 model_gb=14.2\n") == (2, "model_gb=14.2")
    assert c.parse_tp("none model_140GB_does_not_fit_tp1") == (None, "model_140GB_does_not_fit_tp1")
    assert c.parse_tp("") == (None, "")


def _load(itl="10.0", errors=0):
    return f"LOAD requests=10 errors={errors} out_tok_per_s=500.0 itl_p50_ms={itl} e2e_p99_ms=900"


def test_vllm_attach_cycles() -> None:
    m = _mod("_case_vllm_attach_cycles")
    caps = [{"rc": 0, "workers_with_kernels": 2, "load": _load(), "wall_s": 40} for _ in range(3)]
    rounds = {f"{p}{i}": _load(f"{10.0 + 0.01 * i:.2f}") for p in ("base", "idle", "after") for i in (1, 2, 3)}
    res = {"rounds": rounds, "caps": caps, "sys": [{"pid": 1, "rc": 0, "kernels": 5}], "mem0": 1000, "mem1": 1030}
    assert m.judge(res, 2).status == PASS
    # the known signatures: captures that exit 0 with no worker records, rocprof-sys-attach failing plainly
    attach_no_kernels = dict(
        res, caps=[dict(c, workers_with_kernels=0) for c in caps], sys=[{"pid": 1, "rc": 1, "kernels": 0}]
    )
    v = m.judge(attach_no_kernels, 2)
    assert v.status == FAIL
    assert _keys(v) == {"attach_skipped_in_pytorch_processes", "rocprof_sys_attach_vllm_workers"}
    # crashes, partial captures and unreadable output are new, never the known keys
    crash = dict(
        res,
        caps=[dict(caps[0], rc=139, workers_with_kernels=0), *caps[1:]],
        sys=[{"pid": 1, "rc": 139, "kernels": 0}],
    )
    assert _keys(m.judge(crash, 2)) == {None}
    assert _keys(m.judge(dict(res, caps=[dict(caps[0], workers_with_kernels=1)]), 2)) == {None}
    assert _keys(m.judge(dict(res, sys=[{"pid": 1, "rc": 0, "kernels": 0, "unreadable": 1}]), 2)) == {None}
    errs = dict(res, rounds=dict(rounds, idle1=_load(errors=3)))
    assert None in _keys(m.judge(errs, 2))
    assert m.judge(dict(res, rounds=dict(rounds, base2=_load(errors=3))), 2).status == INFRA_ERROR
    # ITL on the area's interval rule: every after round 10% slower is over the 1% limit
    slow = dict(res, rounds={**rounds, **{f"after{i}": _load("11.0") for i in (1, 2, 3)}})
    assert m.judge(slow, 2).findings[0].check == "over_limit"
    assert m.judge(dict(res, rounds=dict(rounds, idle1=_load("nan"))), 2).status == "INCONCLUSIVE"
    assert m.judge({"server_failed": "none"}, 2).status == INFRA_ERROR


def test_training_soak() -> None:
    m = _mod("_case_training_soak")
    win = [
        f"WIN k={k} kind={'tprof' if k % 2 == 0 else 'roctx'} step={50 + 500 * k} pre_ms=1000.0 in_ms=1100.0 "
        f"post_ms=1005.0 rss_mb={5000 + k} gpu_reserved_mb=100 trace_bytes={3600000 if k % 2 == 0 else -1} "
        f"in_steps=1300.0,1100.0,1100.0,1100.0,1400.0 post_steps=1030.0,1009.0,1005.0,1004.0,1003.0,1002.0,1001.0,"
        "1001.0,1000.0,1000.0"
        for k in range(4)
    ]
    soak = [
        "SOAK steps=28000 seconds=28800 windows=4 first_hour_ms=1000.0 last_hour_ms=1005.0 span_s=28500 loss=7.1 "
        "finite=True"
    ]
    res = {
        "rc": 0,
        "ranks_with_kernels": 8,
        "traces": "TRACES files=1 kernels=0 unreadable=0",
        "win": win,
        "soak": soak,
    }
    v = m.judge(res, 8, 28800)
    assert v.status == PASS
    assert v.evidence["slow_recoveries"] == 0
    assert v.evidence["recovery_steps_median"] == 0
    # steps after the window 2% slower: the rolling 5-step median never comes within 1% of the steps before it
    slow_post = "post_steps=" + ",".join(["1020.0"] * 10)
    slow = dict(res, win=[x.split(" post_steps=")[0] + " " + slow_post for x in win])
    assert m.judge(slow, 8, 28800).findings[0].check == "slow_recovery"
    stall = dict(res, win=[x.replace("in_steps=1300.0", "in_steps=2500.0") for x in win])
    assert m.judge(stall, 8, 28800).findings[0].check == "start_stop_stall"
    assert m.judge(dict(res, soak=[]), 8, 28800).findings[0].check == "no_soak_summary"
    drift = dict(res, soak=[soak[0].replace("last_hour_ms=1005.0", "last_hour_ms=1020.0")])
    assert m.judge(drift, 8, 28800).findings[0].check == "residual_slowdown"
    assert m.judge(dict(res, ranks_with_kernels=4), 8, 28800).findings[0].check == "records_from_too_few_ranks"
    # an early end fails; a run stopped at its time limit fails
    early = dict(res, soak=[soak[0].replace("seconds=28800", "seconds=9000")])
    assert m.judge(early, 8, 28800).findings[0].check == "soak_ended_early"
    assert m.judge(dict(res, rc=124), 8, 28800).findings[0].check == "exit_124"
    # below 2 h the first and last hour overlap: drift not judged (INCONCLUSIVE), even when it looks large
    short = (
        "SOAK steps=900 seconds=1800 windows=4 first_hour_ms=1000.0 last_hour_ms=nan span_s=1700 loss=7.1 finite=True"
    )
    v = m.judge(dict(res, soak=[short]), 8, 1800)
    assert v.status == INCONCLUSIVE
    assert "drift not judged" in v.reason


def test_serving_soak() -> None:
    m = _mod("_case_serving_soak")
    minutes = [
        f"MINUTE i={i} at_s={60 * i} conc=8 window={int(i % 15 == 0)} LOAD requests=20 errors=0 out_tok_per_s=900 "
        f"ttft_p50_ms=100 ttft_p99_ms=200 itl_p50_ms={'20.0' if i < 400 else '20.1'} itl_p99_ms=30 e2e_p99_ms=6000"
        for i in range(480)
    ]
    windows = [
        f"WINDOW k={k} at_s={900 * k} stop_http=200 stop_s=40.0 rss_mb={50000 + 10 * k} TRACES files=8 "
        f"files_with_kernels=8 kernels=900 bytes=1 unreadable=0 per_file=1"
        for k in range(1, 30)
    ]
    res = {"minutes": minutes, "windows": windows, "alive": True, "rss_before": 49000, "requested_s": 28800}
    res["ran_s"] = 28800
    v = m.judge(res, 8)
    assert v.status == PASS
    nok = dict(res, windows=[x.replace("files_with_kernels=8", "files_with_kernels=0") for x in windows])
    assert _keys(m.judge(nok, 8)) == {None}
    assert _keys(m.judge(nok, 8, clock_gap_s=10.0)) == {"kineto_clock_gap"}
    # a soak stopped early (the server passed the memory limit) fails; its drift on a shorter run is not the verdict
    grow = [x.replace(f"rss_mb={50000 + 10 * k}", f"rss_mb={50000 + 200 * k}") for k, x in enumerate(windows, 1)]
    early = dict(res, windows=grow, early="server_rss_130000MB_passed_128000MB_at_9000s", ran_s=9000)
    v = m.judge(early, 8)
    assert v.status == FAIL
    assert [f.check for f in v.findings] == ["soak_ended_early"]
    assert "after 2.50 h of 8.00 h" in v.findings[0].detail
    assert len(v.reported) == 1  # the memory growth per window stays a report
    died = dict(res, alive=False)
    assert m.judge(died, 8).findings[0].check == "server_died"
    drift = dict(res, minutes=[x.replace("itl_p50_ms=20.1", "itl_p50_ms=22.0") for x in minutes])
    assert m.judge(drift, 8).findings[0].check == "residual_slowdown"
    # a 1-hour soak (ROCM_TEST_PROFILER_SOAK_HOURS=1): first and last hour would be the same minutes: not judged
    one = dict(res, minutes=minutes[:60], windows=windows[:3], requested_s=3600, ran_s=3600)
    v = m.judge(one, 8)
    assert v.status == INCONCLUSIVE
    assert "drift not judged" in v.reason


def test_stream_deadlock_without_gdb() -> None:
    m = _mod("_case_stream_deadlock")
    out = []
    for mode, count in (("none", 2), ("kernel", 2), ("sys", 3), ("hip_runtime", 3), ("sys_keep", 2)):
        for r in range(1, count + 1):
            hung = (mode, r) in {("sys", 1), ("sys", 2), ("hip_runtime", 3)}
            st = "no_stack" if hung else None
            out.append(dict(mode=mode, run=r, rc=124 if hung else 0, hung=hung, done=not hung, stacks=st, detail="d"))
    v = m.judge({"runs": out, "gdb": False})
    assert v.status == FAIL
    assert _keys(v) == {"stream_cycle_deadlock"}  # hangs under --sys-trace / --hip-runtime-trace: the known deadlock
    assert v.reported == [m.NO_GDB]
    out[2] = dict(out[2], rc=124, hung=True, done=False, stacks="no_stack")  # kernel run 1 hangs too
    assert None in _keys(m.judge({"runs": out, "gdb": False}))
    assert _keys(m.judge({"runs": out, "gdb": True})) == {None}  # with gdb: no stacks and nothing classified


def test_device_counter_lock_victim_reports_other_gpus() -> None:
    m = _mod("_case_device_counter_lock_victim")
    cyc = {"session_started": True, "alone": [10] * 5, "with": [10] * 5, "hipfail": ""}
    res = {"cycles": [cyc] * 3, "opt_app": [{}, {}, {}], "other_gpu_processes_on_the_node": [19625, 2549799]}
    v = m.judge(res)
    assert v.status == PASS
    assert v.reported == ["GPU processes on the node's other GPUs at the start (not judged): [19625, 2549799]"]
    v = m.judge({"idle_wait_left": [3], "other_gpu_processes_on_the_node": [4]})
    assert v.status == INFRA_ERROR
    assert v.reason == "other processes on the GPU under test (pids [3])"


def test_attach_cases_are_marked_for_the_ptrace_gate() -> None:
    attach = {c.id for c in CASES if c.attach}
    assert attach == {"rpo_35_pcs_attach_recovery", "rpo_40_mqd_restored_after_profiling", "rpo_81_vllm_attach_cycles"}


def test_device_counter_lock_victim_without_the_device_lock() -> None:
    """2026-12-08/10 CI containers: no CAP_PERFMON or CAP_SYS_ADMIN, the SDK warned that the device could not be
    locked, and the case passed next to an unlocked session; now it is not applicable there."""
    m = _mod("_case_device_counter_lock_victim")
    cyc = {"session_started": True, "alone": [1.2] * 5, "with": [1.2] * 5, "hipfail": ""}
    base = {"cycles": [cyc] * 3, "opt_app": [{}, {}, {}]}
    warn = [
        "daemon1.log",
        "W1210 ioctl.cpp:102] GPU device could not be locked for profiling due to lack of permissions",
    ]
    v = m.judge(dict(base, session_caps={"perfmon": False, "sys_admin": False}, perm_warning=warn))
    assert v.status == UNSUPPORTED
    assert "without CAP_PERFMON and CAP_SYS_ADMIN" in v.reason
    assert "ioctl.cpp:102" in v.reason
    assert m.judge(dict(base, session_caps=None, perm_warning=warn)).status == UNSUPPORTED
    assert m.judge(dict(base, session_caps={"perfmon": True, "sys_admin": False})).status == PASS
    assert m.judge(dict(base, session_caps=None)).status == PASS


def test_device_counter_victim_driver_keeps_the_lock_warning_and_every_total(tmp_path, monkeypatch) -> None:
    """The paired runs keep the SDK's device-lock permission warning (the case is not applicable on it) and a session
    without counter data makes the cycle's positive control fail instead of being skipped."""
    drv = _driver_module("device_counter_lock_victim")
    emitted: list = []
    totals = iter([5, None, 7, 9, 11] + [8] * 10)

    def session_run(s, w, tag, longest, times, rcs):
        (tmp_path / f"daemon{tag}.log").write_text(
            "W1210 ioctl.cpp:102] GPU device could not be locked for profiling due to lack of permissions\n"
            if tag == "1_0"
            else "READY\n"
        )
        times.append(1.0)
        rcs.append(0)
        return True, 0, next(totals), ""

    monkeypatch.setattr(drv, "victim", lambda s, log, rcs=None: (rcs.append(0) if rcs is not None else None) or 1.0)
    monkeypatch.setattr(drv, "session_run", session_run)
    monkeypatch.setattr(drv, "session_caps", lambda: None)
    for name, value in (
        ("spec", lambda: {"work": str(tmp_path), "gpu": "0"}),
        ("wait_idle_gpu", lambda g, t: []),
        ("kfd_sysfs_pids", lambda: []),
        ("opt_app_check", lambda log, tag: {}),
        ("hipfail", lambda log: ""),
        ("log", lambda msg: None),
        ("emit", emitted.append),
    ):
        monkeypatch.setattr(drv.n, name, value)
    drv.main()
    out = emitted[0]
    assert out["perm_warning"][0] == "daemon1_0.log"
    assert out["cycles"][0]["session_total"] is None
    assert out["cycles"][1]["session_total"] == 8
    v = _mod("_case_device_counter_lock_victim").judge(out)
    assert v.status == UNSUPPORTED


def test_device_counter_victim_timing_has_no_polling_step(tmp_path, monkeypatch) -> None:
    drv = _driver_module("device_counter_lock_victim")
    monkeypatch.setattr(drv, "VICTIM_KERNELS", "0")
    s = {"opt_app": "/bin/sleep"}
    monkeypatch.setattr(drv.n, "start", lambda cmd, log, **kw: drv.subprocess.Popen(["sleep", "0.13"]))
    t = drv.victim(s, str(tmp_path / "v.log"))
    assert 0.12 < t < 0.17


def test_stream_deadlock_queue_stall_on_gfx1151() -> None:
    """gfx1151 without gdb (2026-12-08 Strix Halo CI): every stackless --hip-runtime-trace hang is the reported queue
    stall; stackless --sys-trace hangs keep the existing rule (known without gdb); a hang with the deadlock's stacks
    stays known (Strix Halo with gdb, 2026-12-11: 10 of 10 hangs had them)."""
    m = _mod("_case_stream_deadlock")
    out = []
    for mode, count in (("none", 2), ("kernel", 2), ("sys", 3), ("hip_runtime", 3), ("sys_keep", 2)):
        for r in range(1, count + 1):
            hung = mode in ("hip_runtime",) or (mode, r) == ("sys", 1)
            st = "no_stack" if hung else None
            out.append(dict(mode=mode, run=r, rc=124 if hung else 0, hung=hung, done=not hung, stacks=st, detail="d"))
    v = m.judge({"runs": out, "gdb": False}, "gfx1151")
    assert v.status == FAIL
    assert [(f.where, f.check, f.known) for f in v.findings] == [
        ("sys.1", "unclassified_hang", "stream_cycle_deadlock")
    ]
    stalls = [x for x in v.reported if x.startswith(m.STALL_KEY)]
    assert len(stalls) == 3
    assert stalls[0].startswith("hip_runtime_trace_queue_stall: hip_runtime.1 under --hip-runtime-trace on gfx1151")
    hr_only = [dict(x, hung=False, rc=0, done=True, stacks=None) if x["mode"] == "sys" else x for x in out]
    v = m.judge({"runs": hr_only, "gdb": False}, "gfx1151")
    assert v.status == PASS
    assert len([x for x in v.reported if x.startswith(m.STALL_KEY)]) == 3
    known = [dict(x, stacks="async_callback_deadlock") if x["hung"] else x for x in out]
    v = m.judge({"runs": known, "gdb": True}, "gfx1151")
    assert _keys(v) == {"stream_cycle_deadlock"}
    assert not [x for x in v.reported if x.startswith(m.STALL_KEY)]
    v = m.judge({"runs": out, "gdb": False}, "gfx942")  # other GPUs unchanged: stackless legacy hangs are known
    assert _keys(v) == {"stream_cycle_deadlock"}
    assert not [x for x in v.reported if x.startswith(m.STALL_KEY)]


def test_node_runs_through_the_shared_node_helper(tmp_path, monkeypatch) -> None:
    n = _node()
    rc, hung = n.run_watch(["sh", "-c", "echo x; sleep 30"], str(tmp_path / "w.log"), 1, 20, stacks=True)
    assert (rc, hung) == (124, True)
    rc, hung = n.run_watch(["sh", "-c", "exit 3"], str(tmp_path / "e.log"), 5, 20)
    assert (rc, hung) == (3, False)
    monkeypatch.setattr(n.privileged, "root_access", lambda: "sudo")
    monkeypatch.setattr(n.privileged, "sudo_path", lambda: "/usr/bin/sudo")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    argv, env = n.as_root(["true"], {"X": "1"})
    assert env is None
    assert argv[:3] == ["/usr/bin/sudo", "-n", "env"]
    assert "X=1" in argv
    assert argv[-1].endswith("/true")  # a bare program name is resolved before root runs it
    monkeypatch.setattr(n.privileged, "root_access", lambda: "")
    monkeypatch.setattr(n.privileged, "no_root_reason", lambda: "no sudo binary on PATH and not root")
    with pytest.raises(n.privileged.NoRootAccessError):
        n.as_root(["true"])


def test_checked_marks_keys_only_for_oracle_verdicts() -> None:
    from tests.common.profiler.verdict import Verdict

    u = _util
    v = u.checked(Verdict(PASS), "blocking_wait_spin", clock_gap_s=0.0)
    assert v.checked == {"blocking_wait_spin"}
    assert "kineto_clock_gap" in v.not_applicable
    assert u.checked(Verdict(FAIL), clock_gap_s=5.0).checked == {"kineto_clock_gap"}
    assert u.checked(Verdict(INFRA_ERROR), "blocking_wait_spin").checked is None


def test_duplicate_registration_needs_linux_6_17() -> None:
    from tests.common.profiler.verdict import Verdict

    assert _util.linux_below("6.8.0-111-generic", (6, 17))
    assert not _util.linux_below("7.0.0-44-generic", (6, 17))
    assert not _util.linux_below("", (6, 17))
    v = _util.dup_registration_checked(Verdict(PASS), "6.8.0-111-generic")
    assert v.checked == {_util.DUP_KEY}
    assert _util.DUP_KEY in v.not_applicable
    assert not _util.dup_registration_checked(Verdict(PASS), "7.0.0-44-generic").not_applicable


def test_tprof_start_stop_stall_is_the_known_stop_stall_and_only_that_rule() -> None:
    """49: a stall over one step is the known torch.profiler stop stall; the recovery and the measured steps are still
    judged as new when they fail."""
    m = _mod("_case_tprof_start_stop")

    def runs_with(cycle):
        out = []
        for r in (1, 2, 3):
            for k, e in (("prof", "2.0"), ("ctrl", "2.0"), ("prof_read", "3.2"), ("ctrl_burst", "3.2")):
                steps = _ss_steps(cycle if k == "prof" else None, r=r, jitter=0.001)
                line = (
                    f"SS mode={k} base_ms=2.0 end_ms={e} median_after_stop_pct=1.0 worst_after_stop_pct=3.0 "
                    f"empty_windows=0 stop_ms=25.0 burst_ms=0.0 steps_ms={steps}"
                )
                out.append({"run": r, "kind": k, "rc": 0, "hung": False, "line": line})
        return out

    v = m.judge({"runs": runs_with([2.0] * 5 + [2.6, 2.2, 10.0] + [2.0] * 8)})
    assert v.status == FAIL
    assert {(f.where, f.known) for f in v.findings} == {("stall", "tprof_stop_stall")}
    v = m.judge({"runs": runs_with([2.0] * 5 + [2.6, 2.2, 10.0] + [2.2] * 8)})
    keys = {f.where: f.known for f in v.findings}
    assert keys["stall"] == "tprof_stop_stall"
    assert keys["recovery"] is None
    assert keys["measured_steps_after_recovery"] is None


def test_pending_commands_signal_pool_crash_is_known_only_with_its_frame() -> None:
    """56: a mode killed by SIGSEGV in rocprofiler-sdk's signal pool release (its PC line in the kept crash lines) is
    the known signal-pool crash, its missing kernels too; a SIGSEGV without the frame stays new."""
    m = _mod("_case_pending_commands")
    ok = {"rc": 0, "kernels": 20000, "unreadable": 0, "tail": ""}
    pc = "*** SIGSEGV received at time=1 ***\nPC: @ 0x7f (unknown) rocprofiler::common::container::pool<>::release()"
    crash = {"rc": -11, "kernels": 0, "unreadable": 0, "tail": pc}
    v = m.judge({"sys": crash, "hip_runtime": ok, "legacy": ok})
    assert v.status == FAIL
    assert {(f.check, f.known) for f in v.findings} == {
        ("run_failed", "signal_pool_release_crash"),
        ("incomplete", "signal_pool_release_crash"),
    }
    v = m.judge({"sys": dict(crash, tail="*** SIGSEGV received at time=1 ***"), "hip_runtime": ok, "legacy": ok})
    assert {f.known for f in v.findings} == {None}

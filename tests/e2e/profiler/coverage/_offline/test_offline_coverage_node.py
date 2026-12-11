# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the feature-coverage cases that need root, several GPUs or the whole node
(tests/e2e/profiler/coverage/_cases_node.py and _oracles_node.py). No GPU needed."""

from __future__ import annotations

import pathlib
import sys

import pytest

from tests.e2e.profiler.coverage import _oracles_node as o
from tests.e2e.profiler.coverage._all import CASES
from tests.e2e.profiler.coverage._lab import judge

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

CASE = {c.sid: c for c in CASES}


def keys(ev: dict) -> list[str]:
    return [str(x).split(":", 1)[0] for x in ev.get("known", [])]


def test_all_cases():
    assert len(CASES) == 77


def test_markers_from_table():
    gated = [c.id for c in CASES if c.risky]
    assert gated == ["rpo_177_cb_10"]
    assert all(c.gpus == 1 and not c.root for c in CASES if c.ci == "nightly")
    assert {c.sid for c in CASES if c.gpus == "all"} == {
        "s_06",
        "com_01",
        "at_05",
        "pg_01",
        "pg_02",
        "pg_04",
        "pg_05",
        "pg_06",
    }


def _com01(bw=None, rc=None, drop=(), rounds=(1, 2, 3, 4, 5), rec="12,34", jitter=0.002):
    """com01 lines for a warm-up run and every mode and round; bw/rc override per mode, drop leaves (mode, round) out;
    the unprofiled and the profiled bandwidth move by +-jitter (relative, opposite ways) per round, so the intervals
    have a width."""
    bw = {
        "none": (100.0, 200.0),
        "kernel": (99.5, 199.0),
        "rccl": (99.6, 199.5),
        "kernel_rccl": (99.0, 198.0),
        "sys": (99.0, 198.0),
        **(bw or {}),
    }
    out = (
        "com01 seed=1 order=none:0 (run0: warm-up, discarded)\n"
        "com01 mode=none run0 rc=0 records=- 33554432:50 134217728:60\n"
    )
    for r in rounds:
        for m, (a, b) in bw.items():
            f = 1 + jitter * (r % 3 - 1) * (1 if m == "none" else -1)
            if (m, r) not in drop:
                recs = "-" if m == "none" else rec
                out += (
                    f"com01 mode={m} run{r} rc={(rc or {}).get(m, 0)} records={recs} "
                    f"33554432:{a * f:.3f} 134217728:{b * f:.3f}\n"
                )
    return out


def test_com01_bandwidth_cost_is_judged_on_intervals_with_no_known_tag():
    """No filed issue covers a bandwidth cost: a mode whose interval lies above 5% at 32 MB or more is a new FAIL
    (system trace included); the rate metric is unprofiled / profiled - 1; the warm-up run is not counted."""
    v, ev = o.com01_oracle(_com01({"sys": (91.4, 198.0)}))
    assert v == "FAIL"
    assert keys(ev) == []
    assert "sys@32MB" in ev["new"]
    assert ev["sys_worst_rate_overhead_pct_32MB_up"] == pytest.approx(9.5, abs=0.05)  # geometric mean of the rounds
    v, ev = o.com01_oracle(_com01({"sys": (91.4, 198.0), "kernel": (90.0, 199.0)}))
    assert "kernel@32MB" in ev["new"]
    assert "sys@32MB" in ev["new"]
    v, ev = o.com01_oracle(_com01())
    assert v == "PASS"
    assert ev["rounds"] == 5
    # an interval that straddles 5% is INCONCLUSIVE, not FAIL
    noisy = _com01({"sys": (95.2, 198.0)}, jitter=0.03)
    assert o.com01_oracle(noisy)[0] == "INCONCLUSIVE"
    # no message size from 32 MB in the baseline runs (a shortened sweep): nothing judged, INFRA_ERROR, not PASS
    small = "\n".join(ln.split(" 33554432:")[0] + " 1048576:10.0" for ln in _com01().splitlines()) + "\n"
    v, ev = o.com01_oracle(small)
    assert v == "INFRA_ERROR"
    assert ev["reason"].startswith("no_message_size_from_32MB")


def test_com01_a_crashed_missing_or_untraced_mode_fails():
    """A profiled mode that crashed (no bandwidth printed), ran short or wrote no records of its domain fails."""
    crashed = _com01(rc={"rccl": 139}).replace(
        "com01 mode=rccl run1 rc=139 records=12,34 33554432:99.401 134217728:199.101",
        "com01 mode=rccl run1 rc=139 records=12,34 ",
    )
    v, ev = o.com01_oracle(crashed)
    assert v == "FAIL"
    assert ev["new"].startswith("profiled_all_reduce_failed:rccl:r1:rc139/r2:rc139")
    v, ev = o.com01_oracle(_com01(drop=tuple(("sys", r) for r in (1, 2, 3, 4, 5))))
    assert ev["new"] == "profiled_all_reduce_failed:sys:0_of_5_rounds"
    v, ev = o.com01_oracle(_com01(rec="0,34"))
    assert v == "FAIL"
    assert "kernel:r1:no_kernel_records" in ev["new"]
    assert "rccl" not in ev["new"].split("kernel_rccl")[0]
    v, ev = o.com01_oracle(_com01(rc={"none": 1}))
    assert v == "INFRA_ERROR"
    assert ev["reason"].startswith("baseline_all_reduce_failed_or_missing")


def test_partition_oracles_need_their_fields():
    pg = "pg mode=SPX gpu_agents=8 x\n"
    f5 = o.pg_oracle("pg05")
    assert f5(pg + "pg05 processes=8 complete_traces=8 wall=3s\n")[0] == "PASS"
    assert f5(pg + "pg05 processes=8 complete_traces=7 wall=3s\n")[0] == "FAIL"
    v, ev = f5(pg + "pg05 wall=3s\n")
    assert (v, ev["reason"]) == ("INFRA_ERROR", "no_processes_or_complete_traces_count_in_the_result_line")
    f6 = o.pg_oracle("pg06")
    assert f6(pg + "pg06 visible=0 rc=0 kernels=10 launched=10 agent_ids=[1]\n")[0] == "PASS"
    assert f6(pg + "pg06 visible=0 rc=0 kernels=9 launched=10 agent_ids=[1]\n")[0] == "FAIL"
    v, ev = f6(pg + "pg06 counters listed on partition 0: 300 lines\n")
    assert (v, ev["reason"]) == ("INFRA_ERROR", "no_visible_partition_line_with_kernels_and_launched")


def test_at09_missing_line_is_not_the_known_defect():
    f = o.at_oracle("at09 ", o.at09)
    v, ev = f("at09 rocprofv3_rc=0\n")
    assert (v, ev["reason"]) == ("INFRA_ERROR", "no_at09_result_line(kernels_written_missing)")
    v, ev = f("at09 target_rc=143 kernels_written=0 attached=1 last_step=STEP 9\n")
    assert (v, keys(ev), ev["checked"]) == ("FAIL", ["attach_sigterm_no_records"], ["attach_sigterm_no_records"])
    v, ev = f("at09 target_rc=139 kernels_written=0 attached=1 last_step=STEP 9\n")
    assert (v, ev["new"]) == ("FAIL", "0_records_and_target_rc139")
    assert "known" not in ev
    assert f("at09 target_rc=143 kernels_written=1200 attached=1 last_step=STEP 9\n")[0] == "PASS"
    assert f("at09 target_rc=143 kernels_written=0 attached=0 last_step=\n")[0] == "INFRA_ERROR"


EVICT = (
    "evict victim_rc=0 hog_rc=0 victim=[READY victim GiB=150 DONE victim launches=56550] hog=[READY hog DONE hog] "
    "driver=[q_create=4 runlist=184 evict_q={} events=1109] profiler=[regions: [('KFD_EVENT_QUEUE', 712), "
    "('KFD_QUEUE', {})] kernels: (56700,)]\n"
)


def test_ob05_queue_records_when_the_driver_evicted():
    v, ev = o.g_evict(EVICT.format(80, 72))
    assert (v, ev["kfd_queue_records"], ev["driver_evict_q_node_wide"]) == ("PASS", 72, 80)
    v, ev = o.g_evict(EVICT.format(80, 0))
    assert (v, ev["new"]) == ("FAIL", "driver_evicted_queues_80_times_and_kfd_trace_has_no_queue_record")
    assert o.g_evict(EVICT.format(0, 0))[0] == "INCONCLUSIVE"
    assert o.g_evict(EVICT.format(80, 72).replace("victim_rc=0", "victim_rc=139"))[0] == "FAIL"
    v, ev = o.g_evict(
        EVICT.format(80, 72).replace("q_create=4 runlist=184 evict_q=80 events=1109", "bpftrace_failed=x")
    )
    assert (v, ev["reason"]) == ("INFRA_ERROR", "driver_eviction_count_missing(bpftrace)")


def test_g_measure_needs_every_mode():
    f = o.g_measure("drv mode=", ["q_create", "runlist"])
    full = "drv mode=none rc=0 q_create=4 runlist=10\ndrv mode=kt rc=0 q_create=4 runlist=12\n"
    assert f(full)[0] == "PASS"
    v, ev = f(full + "drv mode=sys rc=0 bpftrace_failed=x\n")
    assert (v, ev["reason"]) == ("INFRA_ERROR", "no_values_for_modes:sys")
    assert f(full + "drv mode=pmc rc=134 bpftrace_failed=x\n")[0] == "FAIL"
    perf = o.g_measure("perf mode=", ["task-clock"], o.perf_extra)
    assert perf("perf mode=none run1 rc=0 task-clock=5\nperf mode=kt run1 rc=0 x=1\n")[0] == "SKIP_NO_TOOL"
    # a mode every GPU runs that the driver did not print at all measured nothing: INFRA_ERROR, not PASS
    req = o.g_measure("drv mode=", ["q_create", "runlist"], require=("none", "kt", "sys"))
    v, ev = req(full)
    assert (v, ev["reason"]) == ("INFRA_ERROR", "modes_not_measured:sys")
    assert req(full + "drv mode=sys rc=0 q_create=4 runlist=20\n")[0] == "PASS"
    from tests.e2e.profiler.coverage._cases_node import CASES as NODE_CASES

    ob01 = next(c for c in NODE_CASES if c.id.endswith("_ob_01"))
    assert ob01.oracle(full)[0] == "INFRA_ERROR"  # the case's oracle requires the drv phase's modes


def test_churn_cross_gpu_stall_known():
    rows = []
    for nb, over in (("none", 4), ("plain", 90), ("sys", 60), ("other", 38)):
        for v in ("pmc", "kt", "self"):
            rows.append(
                f"churn neighbour={nb} victim={v} run1 rc=0 neighbour_processes=5 n=8000 wrong=0 over_2x={over} "
                "victim_gpu_id=1 nb_pids_on_victim_gpu=0 nb_pids_on_other_gpus=3 attribution=ok"
            )
    v, ev = o.e_churn("\n".join(rows))
    assert v == "FAIL"
    assert keys(ev) == ["cross_gpu_process_exit_stall"]
    assert ev["without_profiler"] == "reproduced"


def test_dyndbg_control_and_known():
    ctl = "dyndbg mode=none rc=0 new_kernel_lines=66 limit_reached=0 kinds=[]\n"
    kt = "dyndbg mode=kt rc=0 new_kernel_lines=1000 limit_reached=1 kinds=[]\n"
    v, ev = o.g_dyndbg(ctl + kt)
    assert v == "FAIL"
    assert keys(ev) == ["kfd_event_limit"]
    v, ev = o.g_dyndbg(ctl.replace("limit_reached=0", "limit_reached=2") + kt)
    assert v == "INFRA_ERROR"


def test_at02_root_attach_known():
    text = (
        "at02 kerneltrace attacher=root target_owner=root target_found=1 rocprofv3_rc=0 target_rc=0 kernels_traced=10\n"
        "at02 systrace attacher=root target_owner=root target_found=1 rocprofv3_rc=0 target_rc=0 kernels_traced=10\n"
        "at02 cross_user attacher=root target_owner=user target_found=1 rocprofv3_rc=0 target_rc=134 "
        "kernels_traced=10 mmap_errors=0\n"
    )
    v, ev = o.at_oracle("at02", o.at02)(text)
    assert v == "FAIL"
    assert keys(ev) == ["root_attach_user_target"]


def test_rdna_precondition():
    base = (
        "dc plain run1 daemon_rc=0 user_rc=0 daemon[SQ_WAVES: samples=1 monotonic=1 total=0] expected_user_waves=100\n"
    )
    pl = "perf_level gpu=0 level=auto kfd_profiler=0 perf_level_needed=1\n"
    warn = "perf_level_warning src=daemon text=[Agent 1 has power_dpm_force_performance_level=auto]\n"
    v, ev = o.dc_plain("lab_gfx=gfx1151\n" + pl + base + warn)
    assert v == "SKIP_UNSUPPORTED"
    v, ev = o.dc_plain("lab_gfx=gfx1151\n" + pl + base + "perf_level_warning src=none text=[]\n")
    assert v == "FAIL"
    assert ev["new"] == "documented_perf_level_warning_missing"
    v, ev = o.dc_plain("lab_gfx=gfx942\n" + base.replace("total=0", "total=100"))
    assert v == "PASS"


def test_judge_idle_inconclusive():

    dc = CASE["dc_01"]
    text = (
        "dc plain run1 daemon_rc=0 user_rc=0 daemon[SQ_WAVES: samples=1 monotonic=1 total=100] "
        "expected_user_waves=100\nidle_check dc_plain_r1_before scope=gpu1 foreign=[555:python3] fd_scan=sudo "
        "verified=yes\n"
    )
    v, ev = judge(dc, text, 0)
    assert v == "INCONCLUSIVE"
    assert "555:python3" in ev["other_gpu_processes"]


def test_cache_key_separates_cases_with_later_steps():
    from tests.e2e.profiler.coverage._lab import cache_key

    subst = {"R": "/r"}
    assert cache_key(CASE["dc_01"], subst, ["1"]) == cache_key(CASE["dc_02"], subst, ["1"])
    assert cache_key(CASE["dc_01"], subst, ["1"]) != cache_key(CASE["dc_03"], subst, ["1"])
    assert cache_key(CASE["dc_01"], subst, ["1"]) != cache_key(CASE["dc_01"], subst, ["2"])


STRIX_CHURN = (
    "c12 neighbour=churn rc=0 neighbour_processes=229 waves=2432 dispatches=8000 doubled=41 with_restored=0 "
    "doubled_and_restored=0 partial=465 net_waves_wrong=506 net_wrong_whole=41 net_wrong_partial=465 "
    "net_wrong_values=[(2560.0, 168), (2816.0, 1), (2944.0, 1), (3072.0, 5), (3200.0, 1)] restored_on_normal=0 | x\n"
)
STRIX_NONE = (
    "c12 neighbour=none rc=0 neighbour_processes=0 waves=2432 dispatches=8000 doubled=0 with_restored=0 "
    "doubled_and_restored=0 partial=0 net_waves_wrong=0 net_wrong_whole=0 net_wrong_partial=0 net_wrong_values=[] | x\n"
)


def test_c12_rdna_restored_waves_known_only_with_the_signature():
    v, ev = o.g_c12("lab_gfx=gfx1151\n" + STRIX_NONE + STRIX_CHURN)
    assert v == "FAIL"
    assert keys(ev) == ["rdna_restored_waves_zero"]
    assert "new" not in ev
    assert "new" in o.g_c12("lab_gfx=gfx942\n" + STRIX_NONE + STRIX_CHURN)[1]
    for bad in (
        STRIX_CHURN.replace("(2560.0, 168)", "(2000.0, 168)"),
        STRIX_CHURN.replace("with_restored=0", "with_restored=3"),
        STRIX_CHURN.replace(" waves=2432", ""),
    ):
        v, ev = o.g_c12("lab_gfx=gfx1151\n" + STRIX_NONE + bad)
        assert v == "FAIL"
        assert "new" in ev
        assert "known" not in ev


def test_i04_unsupported_modes_reported():
    text = (
        "== bare rc=0 wall_ms=1001 launch_sync_ns=7344.1\n== kernel rc=0 wall_ms=3455 launch_sync_ns=10950.1\n"
        "== pcs skipped=unsupported(pcs_not_on_this_gpu)\n"
    )
    v, ev = o.interfaces_oracle(text)
    assert v == "PASS"
    assert ev["unsupported_modes"] == "pcs"
    assert o.interfaces_oracle(text + "== pmc rc=1 wall_ms=1 launch_sync_ns=NA\n")[0] == "FAIL"


def test_at03_needs_an_attached_cycle():
    def text(rc, kernels, grow):
        return "".join(
            f"at03 cycle={i} rc={rc} rss_kb={1000 * i}->{1000 * i + grow} steps_during=900 kernels={kernels}\n"
            for i in range(1, 21)
        )

    v, ev = o.at_oracle("at03", o.at03)(text(1, 0, 0))  # every attach refused: nothing could grow
    assert v == "FAIL"
    assert ev["new"] == "no_attach_cycle_attached_and_recorded_kernels"
    assert ev["cycles_attached_with_records"] == 0
    assert o.at_oracle("at03", o.at03)(text(0, 0, 0))[0] == "FAIL"  # attached, but no records to judge per record
    assert o.at_oracle("at03", o.at03)(text(0, 5000, 10))[0] == "PASS"
    v, ev = o.at_oracle("at03", o.at03)(text(0, 5000, 400))
    assert v == "FAIL"
    assert "new" not in ev
    assert ev["known"][0].startswith("attach_cycle_heap")


def test_attach_cases_are_marked_for_the_ptrace_gate():
    attach = {c.id for c in CASES if c.attach}
    assert attach == {
        "rpo_144_at_05",
        "rpo_146_at_02",
        "rpo_147_at_03",
        "rpo_148_at_04",
        "rpo_150_at_08",
        "rpo_151_at_09",
    }  # not at_01 (attach-ready, never attached) and not at_07 (checks the refusal a normal user gets)


def test_device_counting_without_capabilities_is_not_applicable():
    plain = "dc plain run1 daemon_rc=0 user_rc=0 daemon[SQ_WAVES: samples=9 monotonic=True total=0] "
    plain += "expected_user_waves=4864000\n"
    pmc = plain.replace("dc plain", "dc pmc").replace("total=0", "total=1216")
    warn = "perm_warning src=dc_plain_r1/daemon.log:3 text=[W1208 ioctl.cpp:102 Device 6421 could not be locked]\n"
    no_caps = "lab_gfx=gfx950\nsession_caps perfmon=0 sys_admin=0\n"
    for oracle in (o.dc_plain, o.d_dc):
        v, ev = oracle(no_caps + plain + pmc + warn)
        assert v == "SKIP_UNSUPPORTED", oracle
        assert ev["reason"].startswith("device-wide counting cannot see other processes' waves here (session total 0")
        assert ev["reason"].endswith(
            "SDK warning in dc_plain_r1/daemon.log:3: W1208 ioctl.cpp:102 Device 6421 could not be locked"
        )
    for caps in ("session_caps perfmon=1 sys_admin=0\n", "session_caps unknown\n", ""):
        v, ev = o.dc_plain("lab_gfx=gfx950\n" + caps + plain)
        assert (v, ev["new"]) == ("FAIL", "daemon_total_not_the_waves_launched")
        v, ev = o.d_dc("lab_gfx=gfx950\n" + caps + plain + pmc)
        assert v == "FAIL"
        assert keys(ev) == ["concurrent_counter_sessions"]
    ok = plain.replace("total=0", "total=4864000")
    assert o.dc_plain(no_caps + ok)[0] == "PASS"


def test_rocgdb_without_ptrace_is_not_applicable():
    says = "gdb_says=[warning: the /proc/sys/kernel/yama/ptrace_scope setting of 1 might prevent attaching]"
    text = (
        f"gdb target=plain gdb_rc=1 target_rc=0 steps=3277 samples=0 agents=0 enable_debug_failed=0 "
        f"ptrace_denied=1 {says}\n"
        f"gdb target=pcs gdb_rc=1 target_rc=0 steps=2241 samples=3435 agents=0 enable_debug_failed=0 "
        f"ptrace_denied=1 {says}\n"
    )
    v, ev = o.g_gdb(text)
    assert v == "SKIP_UNSUPPORTED"
    assert ev["reason"] == o.GDB_NO_PTRACE
    v, ev = o.g_gdb(text.replace("ptrace_denied=1", "ptrace_denied=0"))
    assert (v, ev["reason"]) == ("INFRA_ERROR", "rocgdb_lists_no_agents_without_pc_sampling")


def test_expected_known_keys_of_the_node_cases():
    import pathlib

    from tests.e2e.profiler._runner import expected_known, known_key_problems
    from tests.e2e.profiler._subarea import SubArea, case_module
    from tests.e2e.profiler.coverage import _cases, _cases_node
    from tests.e2e.profiler.coverage._all import KNOWN_DEFECTS

    conftest = pathlib.Path(_cases.__file__).with_name("conftest.py")
    sub = SubArea.here(str(conftest), known_defects=KNOWN_DEFECTS, conditional_known=_cases.CONDITIONAL_KNOWN)

    def module_of(c):
        return case_module(c, sub)

    assert known_key_problems(CASES, module_of, sub.known(), sub.conditional()) == []
    exp = {c.sid: expected_known(c, module_of(c), sub.known(), sub.conditional()) for c in _cases_node.CASES}
    assert {s: k for s, k in exp.items() if k} == {
        "dc_03": ("concurrent_counter_sessions",),
        "mt_01": ("cross_gpu_process_exit_stall",),
        "c_12": ("rdna_restored_waves_zero",),
        "ob_06": ("kfd_event_limit",),
        "i_01": ("kfd_event_limit",),
        "ob_07": ("pcs_under_debugger_message",),
        "s_06": ("collection_period_lost_launches",),
        "at_01": ("attach_ready_cu_mask",),
        "at_02": ("root_attach_user_target",),
        "at_03": ("attach_cycle_heap",),
        "at_08": ("rocprof_compute_attach_abort",),
        "at_09": ("attach_sigterm_no_records",),
    }
    assert set(_cases_node.KNOWN_DEFECTS) <= set().union(*exp.values())


def test_dyndbg_without_the_rule_is_blocked():
    """The CI container's debugfs write fails: no kernel line could carry the limit message, so nothing is judged."""
    text = "dyndbg unavailable why=[dynamic_debug_not_writable(/sys/kernel/debug/dynamic_debug/control)]\n"
    v, ev = o.g_dyndbg(text)
    assert v == "SKIP_BLOCKED"
    assert "dynamic_debug_not_writable" in ev["reason"]
    for sid in ("ob_06", "i_01"):
        lv, lev = judge(CASE[sid], text, 0)
        assert lv == "SKIP_BLOCKED", (sid, lev)


def test_ob02_footprint_in_a_child_pid_namespace_is_not_applicable():
    ora = CASE["ob_02"].oracle
    v, ev = ora("fp unavailable why=[needs the host pid namespace: KFD sysfs names processes by their host pid]\n")
    assert v == "SKIP_UNSUPPORTED"
    line = "fp mode={} kfd_queues=4 mqds_for_pid=4 vram_mib=40 evicted_ms=0 host_rss_mib=300 threads=5\n"
    v, ev = ora("".join(line.format(m) for m in o.FP_MODES))
    assert (v, ev["kfd_queues_none"]) == ("PASS", 4)
    assert ora(line.format("none"))[0] == "INFRA_ERROR"  # the modes every GPU runs must all be measured


def test_at01_threshold_follows_the_achievable_ratio():
    """Strix Halo 2026-12-08: a 16-CU mask on a 20-CU GPU can only give 1.25, so the old fixed threshold of 2 skipped;
    with the hardware-sized mask the achievable ratio sets the threshold."""
    rd = "at01 ready=0 run1 median_ms=1.0\nat01 ready=1 run1 median_ms=1.0\n"

    def text(cus, mc, ready, plain):
        return rd + "".join(
            f"at01 cumask {t}: cus={cus} full_stream_ms=4.0 mask_cus={mc} reported_mask_cus={mc} masked_stream_ms=1 "
            f"ratio={x}\n"
            for t, x in (("attach-ready", ready), ("plain", plain))
        )

    ora = CASE["at_01"].oracle
    v, ev = ora(text(20, 4, 1.00, 3.89))
    assert v == "FAIL"
    assert keys(ev) == ["attach_ready_cu_mask"]
    assert ora(text(20, 4, 3.80, 3.89))[0] == "PASS"
    v, ev = ora(text(20, 16, 1.00, 1.36))
    assert v == "SKIP_UNSUPPORTED"
    assert ora(text(304, 16, 1.00, 15.22))[0] == "FAIL"
    assert o.achievable_ratio(text(304, 16, 1.0, 15.22)) == 19.0


def test_at01_mask_follows_the_cu_mask_case_rule():
    import importlib
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(o.__file__).parent / "drivers"))
    at_bm = importlib.import_module("at_bm")
    for cus, nx, mc in ((304, 8, 16), (256, 8, 16), (40, 1, 4), (16, 1, 2), (120, 4, 16), (24, 3, 3)):
        assert at_bm.mask_cus(cus, nx) == mc
    assert at_bm.mask_cus(0, 1) == 16


def test_node_drivers_use_the_shared_node_helper():
    import pathlib
    import sys

    drivers = pathlib.Path(o.__file__).parent / "drivers"
    sys.path.insert(0, str(drivers))
    import h8
    import labcommon

    assert h8.lc is labcommon
    for name in ("h8.py", "batch_e.py", "pg_tests.py", "s06_repro.py"):
        src = (drivers / name).read_text()
        assert '"sudo", "-n"' not in src, name
        assert "0xEFFFFFFC" not in src, name


def test_i04_uses_its_own_tracefs_instance(monkeypatch):
    """The node's global trace buffer and tracing_on are never written; the instance is removed even after an error."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "drivers"))
    import bm_interfaces as bi

    calls = []
    monkeypatch.setattr(bi.lc, "capture", lambda argv, **k: (calls.append(("run", argv[-2:])), (0, "", ""))[1])
    monkeypatch.setattr(bi, "tee", lambda path, value, env: calls.append(("tee", path, value)))

    def fail_inside():
        with bi.trace_instance({}) as inst:
            seen.append(inst)
            raise RuntimeError("mode failed")

    seen: list = []
    with pytest.raises(RuntimeError):
        fail_inside()
    inst = seen[0]
    assert inst.startswith(f"{bi.TR}/instances/rocm_test_")
    assert calls[0] == ("run", ["ls", f"{bi.TR}/instances"])  # stale instances of killed drivers first
    assert calls[1] == ("run", ["mkdir", inst])
    assert calls[-1] == ("run", ["rmdir", inst])
    assert all(c[1].startswith(inst) for c in calls if c[0] == "tee")
    assert ("tee", f"{inst}/tracing_on", "0") in calls
    src = pathlib.Path(bi.__file__).read_text()
    assert 'f"{TR}/trace"' not in src
    assert 'f"{TR}/tracing_on"' not in src
    assert "w.wait(timeout=left())" in src
    # an instance left by a driver that was SIGKILLed (its finally never ran) is removed; a live driver's is kept
    alive = {77}
    names = ["rocm_test_77", "rocm_test_88", "other_tool", f"rocm_test_{bi.os.getpid()}"]
    assert bi.stale_instances(names, lambda pid: pid in alive) == ["rocm_test_88"]
    calls.clear()
    monkeypatch.setattr(
        bi.lc, "capture", lambda argv, **k: (calls.append(("run", argv[-2:])), (0, "rocm_test_88\n", ""))[1]
    )
    monkeypatch.setattr(bi.Path, "exists", lambda self: False)
    assert bi.remove_stale_instances({}) == ["rocm_test_88"]
    assert ("tee", f"{bi.TR}/instances/rocm_test_88/tracing_on", "0") in calls
    assert calls[-1] == ("run", ["rmdir", f"{bi.TR}/instances/rocm_test_88"])
    # every run gets the rest of the driver's budget (at most 1,800 s): the driver ends before the case's limit
    monkeypatch.setattr(bi, "DEADLINE", bi.time.monotonic() + 100)
    assert 90 < bi.left() <= 100
    monkeypatch.setattr(bi, "DEADLINE", bi.time.monotonic() - 5)
    assert bi.left() == 30.0


def test_rdna_only_key_is_not_applicable_elsewhere():
    from tests.e2e.profiler.coverage._lab import to_verdict

    ev = o.not_applicable({}, "rdna_restored_waves_zero", "RDNA (gfx1x) only")
    v = to_verdict(next(c for c in CASES if c.sid == "c_12"), "PASS", dict(ev, kind="measurement"))
    assert v.not_applicable == {"rdna_restored_waves_zero": "RDNA (gfx1x) only"}
    assert not v.checked

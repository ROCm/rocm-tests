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
    assert len(CASES) == 79  # fc_09b: the system Perfetto backend, split from fc_09


def test_markers_from_table():
    gated = [c.id for c in CASES if c.risky]
    assert gated == ["rpo_169_opt_07_risky", "rpo_177_cb_10"]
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
        "kernels_traced=10 pkl_errors=1 mmap_errors=0\n"
    )
    v, ev = o.at_oracle("at02", o.at02)(text)
    assert v == "FAIL"
    assert keys(ev) == ["root_attach_user_target"]
    # the same exit without the defect's signature (no unusable attach file in the target's console) is new
    v, ev = o.at_oracle("at02", o.at02)(text.replace("pkl_errors=1", "pkl_errors=0"))
    assert v == "FAIL"
    assert "known" not in ev
    assert ev["new"].startswith("cross_user_attach_failed(")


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
        "at_08": ("rocprof_compute_attach_abort", "root_attach_user_target"),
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


# ----------------------------------------------------------------------------- one-PR review fixes (oracles of 07b)
S06_HDR = "s06r gpus=8 workloads=sweep lcount modes=none kt kt_cp sys_cp runs=2\n"


def _s06(over=None, drop=(), hdr=S06_HDR):
    """s06r lines for 2 runs of every (workload, mode); over[(w, m, r)] replaces a run's fields."""
    good = {
        "sweep": "rc=0 hung=0 elapsed=15s teardown_warning=0 sizes_done=7 result_ok=1",
        "lcount": "rc=0 hung=0 elapsed=9s teardown_warning=0 lost=0 launched=80000 failed=0",
    }
    out = hdr
    for w in ("sweep", "lcount"):
        for m in ("none", "kt", "kt_cp", "sys_cp"):
            for r in (1, 2):
                if (w, m, r) not in drop:
                    out += f"s06r workload={w} mode={m} run{r} {(over or {}).get((w, m, r), good[w])} \n"
    return out


def test_s06_oracle_exit_status_missing_runs_and_known_signatures():
    assert o.s06_oracle(_s06())[0] == "PASS"
    # a profiled crash without a hang (no DONE line) is new, not passed
    crash = {("lcount", "kt", 1): "rc=139 hung=0 elapsed=3s teardown_warning=0 lost= launched= failed="}
    v, ev = o.s06_oracle(_s06(crash))
    assert (v, ev["new"]) == ("FAIL", "lcount_kt")
    assert "known" not in ev
    assert "crashed(rc139,no_DONE_line)" in ev["lcount_kt"]
    # more kernel runs than launches, or a GPU without launches, is wrong even with nothing lost (exit 4)
    extra = {
        (
            "lcount",
            "kt",
            1,
        ): "rc=4 hung=0 elapsed=9s teardown_warning=0 lost=0 launched=800 failed=0 extra=3 idle_gpus=0"
    }
    v, ev = o.s06_oracle(_s06(extra))
    assert (v, ev["new"]) == ("FAIL", "lcount_kt")
    assert "extra_kernel_runs(3,rc4)" in ev["lcount_kt"]
    idle = {
        (
            "lcount",
            "kt",
            1,
        ): "rc=4 hung=0 elapsed=9s teardown_warning=0 lost=0 launched=800 failed=0 extra=0 idle_gpus=1"
    }
    assert "gpus_without_launches(1,rc4)" in o.s06_oracle(_s06(idle))[1]["lcount_kt"]
    # a crash at exit after the DONE line is new too
    late = {("sweep", "sys_cp", 2): "rc=134 hung=0 elapsed=15s teardown_warning=0 sizes_done=7 result_ok=1"}
    assert o.s06_oracle(_s06(late))[1]["new"] == "sweep_sys_cp"
    # a missing profiled mode fails; a missing or failing unprofiled run is INFRA_ERROR
    v, ev = o.s06_oracle(_s06(drop={("sweep", "sys_cp", 1), ("sweep", "sys_cp", 2)}))
    assert (v, ev["new"]) == ("FAIL", "sweep_sys_cp")
    v, ev = o.s06_oracle(_s06(drop={("lcount", "none", 2)}))
    assert v == "INFRA_ERROR"
    assert ev["reason"].startswith("unprofiled_run_failed_or_missing:lcount_none")
    bad_ctl = {("sweep", "none", 1): "rc=1 hung=0 elapsed=9s teardown_warning=0 sizes_done=7 result_ok=0"}
    assert o.s06_oracle(_s06(bad_ctl))[0] == "INFRA_ERROR"
    # the two known signatures under --kernel-trace --collection-period
    sig = {
        ("lcount", "kt_cp", 1): "rc=1 hung=0 elapsed=9s teardown_warning=1 lost=1 launched=80000 failed=0",
        ("sweep", "kt_cp", 2): "rc=137 hung=1 elapsed=80s teardown_warning=0 sizes_done=3 result_ok=",
    }
    v, ev = o.s06_oracle(_s06(sig))
    assert v == "FAIL"
    assert keys(ev) == ["collection_period_lost_launches"]
    assert ev["known"][0].endswith("lcount_kt_cp,sweep_kt_cp")
    assert "new" not in ev
    assert ev["checked"] == ["collection_period_lost_launches"]
    # near misses stay new: a hung lcount, a wrong all-reduce result, failed launches (exit 3), lost launches with
    # another exit status, lost launches outside kt_cp
    for w, m, fields in (
        ("lcount", "kt_cp", "rc=137 hung=1 elapsed=80s teardown_warning=0 lost= launched= failed="),
        ("sweep", "kt_cp", "rc=1 hung=0 elapsed=15s teardown_warning=0 sizes_done=7 result_ok=0"),
        ("lcount", "kt_cp", "rc=3 hung=0 elapsed=9s teardown_warning=0 lost=0 launched=80000 failed=12"),
        ("lcount", "kt_cp", "rc=139 hung=0 elapsed=9s teardown_warning=0 lost=1 launched=80000 failed=0"),
        ("lcount", "kt", "rc=1 hung=0 elapsed=9s teardown_warning=0 lost=1 launched=80000 failed=0"),
    ):
        v, ev = o.s06_oracle(_s06({(w, m, 1): fields}))
        assert (v, ev.get("new"), "known" in ev) == ("FAIL", f"{w}_{m}", False), fields
    # failed launches are judged in every mode (the program's exit 3), also all launches failing with lost=0
    v, ev = o.s06_oracle(_s06({("lcount", "sys_cp", 2): "rc=3 hung=0 lost=0 launched=0 failed=80000"}))
    assert (v, ev["new"]) == ("FAIL", "lcount_sys_cp")


def test_s06_sweep_not_built_runs_lcount_alone():
    hdr = "s06r not_run=sweep reason=[RCCL not found in this ROCm]\n" + S06_HDR.replace("sweep lcount", "lcount")
    text = "".join(ln + "\n" for ln in _s06(hdr=hdr).splitlines() if "workload=sweep" not in ln)
    v, ev = o.s06_oracle(text)
    assert v == "PASS"
    assert ev["sweep"] == "not_run"
    assert ev["reported"] == ["sweep not run: s06_sweep not built (RCCL not found in this ROCm); lcount judged alone"]
    assert o.s06_oracle("s06r build_failed=lcount\n")[0] == "INFRA_ERROR"


def test_s06_driver_reads_the_build_skips(tmp_path):
    sys.path.insert(0, str(pathlib.Path(o.__file__).parent / "drivers"))
    import s06_repro

    (tmp_path / "skipped_programs.txt").write_text("s06_sweep: RCCL not found in this ROCm\nomp_app: no OpenMP\n")
    assert s06_repro.build_skips(str(tmp_path)) == {"s06_sweep": "RCCL not found in this ROCm", "omp_app": "no OpenMP"}
    assert s06_repro.build_skips(str(tmp_path / "none")) == {}


TCC_SOLO = (
    "tcc solo run1 rc=0 | SQ_WAVES: n=3000 exact=3000 (100.0%) | TCC_REQ_sum: n=3000 min=3040 median=3040 max=3151\n"
)


def test_d_tcc_oracle():
    full = TCC_SOLO + TCC_SOLO.replace("solo", "nb_same") + TCC_SOLO.replace("solo", "nb_other")
    assert o.d_tcc(full)[0] == "PASS"
    v, ev = o.d_tcc(full.replace("median=3040", "median=3300", 2).replace("tcc solo", "tcc solo", 1))
    assert v == "FAIL"
    assert ev["new"] == "neighbour_changed_the_L2_request_count"
    assert o.d_tcc("")[0] == "INFRA_ERROR"
    v, ev = o.d_tcc(full.replace("tcc nb_same run1 rc=0", "tcc nb_same run1 rc=139"))  # crashed profiled user
    assert (v, ev["new"]) == ("FAIL", "profiled_--pmc_run_failed:nb_same_run1:signal 11 (SIGSEGV)")
    one_gpu = TCC_SOLO + TCC_SOLO.replace("solo", "nb_same") + "tcc nb_other skipped=second_gpu_is_the_gpu_under_test\n"
    v, ev = o.d_tcc(one_gpu)
    assert (v, ev["nb_other_gpu"]) == ("PASS", "not_run(one_gpu)")
    assert o.d_tcc("tcc unsupported_counters=TCC_REQ_sum\n")[0] == "SKIP_UNSUPPORTED"


def test_g_pcs2_oracle():
    ok = "pcs2 gpus=same rc_a=0 rc_b=0 samples_a=400 samples_b=300 b_message=[]\n"
    assert o.g_pcs2(ok + ok.replace("same", "diff"))[0] == "PASS"
    assert o.g_pcs2("")[0] == "INFRA_ERROR"
    assert o.g_pcs2(ok.replace("rc_b=0", "rc_b=139"))[0] == "FAIL"
    v, ev = o.g_pcs2(ok.replace("samples_b=300", "samples_b=0"))
    assert (v, ev["new"]) == ("FAIL", "a_PC-sampling_process_got_no_samples_or_failed")


AT04 = (
    "at04 rc=0 children=2 trace_dirs=2 per_file=5000 5000 parent_refused=1 target_rc=0 target_hung=0 "
    "child_exits=[11:0/0 12:0/0]\n"
    "at04 sys_parent rc=1 kernels=0 children=2 refused=1\n"
    "at04 sys_child rc=0 kernels=250000 children=2 refused=0\n"
    "at04 sys_target_rc=0 sys_target_hung=0\n"
)


def test_at04_oracle_judges_tools_targets_and_workers():
    f = o.at_oracle("at04", o.at04)
    v, ev = f(AT04)
    assert v == "PASS"
    assert ev["reported"]  # the parent attach of rocprof-sys (no kernels of its own) is reported only
    for bad, why in (
        (("rc=0 children", "rc=139 children"), "rocprofv3_attach_signal_11_(SIGSEGV)"),
        (("per_file=5000 5000", "per_file=5000 0"), "rocprofv3_did_not_trace_every_worker"),
        (
            ("target_rc=0 target_hung=0 ", "target_rc=134 target_hung=0 "),
            "rocprofv3_target:run_failed(signal_6_(SIGABRT))",
        ),
        (("target_rc=0 target_hung=0 ", "target_rc=137 target_hung=1 "), "rocprofv3_target:hung("),
        (("12:0/0", "12:0/11"), "rocprofv3_target_worker_failed:12:0/11"),
        (("sys_child rc=0 kernels=250000", "sys_child rc=1 kernels=0"), "rocprof-sys_child_attach_rc1"),
        (("sys_child rc=0 kernels=250000", "sys_child rc=0 kernels=0"), "rocprof-sys_child_attach_recorded_no_kernels"),
        (("sys_target_rc=0", "sys_target_rc=139"), "rocprof-sys_target:run_failed"),
    ):
        v, ev = f(AT04.replace(*bad))
        assert v == "FAIL", bad
        assert why in ev["new"], (bad, ev["new"])
    v, ev = f(AT04.replace(" target_rc=0 target_hung=0", ""))  # a driver line without the target's status
    assert "rocprofv3_target:no_exit_status" in ev["new"]
    assert f("")[0] == "INFRA_ERROR"


def test_at05_oracle():
    ok = "at05 run{} target_owner=root target_found=1 attach_rc=0 target_rc=0 elapsed=60s kernels=900 sizes_done=7\n"
    text = "".join(ok.format(r) for r in (1, 2, 3))
    assert o.at05_oracle(text)[0] == "PASS"
    assert o.at05_oracle("")[0] == "INFRA_ERROR"
    assert o.at05_oracle(text.replace("target_found=1", "target_found=0", 1))[0] == "INFRA_ERROR"
    for bad in ("attach_rc=1", "target_rc=139", "kernels=0"):
        key = bad.split("=")[0]
        v, ev = o.at05_oracle(text.replace(f"{key}={'900' if key == 'kernels' else '0'}", bad, 1))
        assert (v, ev["new"]) == ("FAIL", "attach_during_all-reduce_failed"), bad


def test_at07_oracle():
    f = o.at_oracle("at07", o.at07)
    ok = "at07 non-root attach rc=5 target_rc=0 target_steps=90 names_cause=1 hint=0 traceback=1\n"
    v, ev = f(ok)
    assert (v, ev["python_traceback"], ev["hint_ptrace_scope_or_root"]) == ("PASS", True, False)
    v, ev = f(ok.replace("names_cause=1", "names_cause=0"))
    assert (v, ev["new"]) == ("FAIL", "failure gives only a status code")
    v, ev = f(ok.replace("target_rc=0", "target_rc=139"))
    assert (v, ev["new"]) == ("FAIL", "failed attach harmed the target")
    assert f(ok.replace("rc=5 ", "rc=0 ", 1))[0] == "FAIL"  # the attach was not refused


AT08 = (
    "at08 pmc rc=0 counter_rows=1200 before=1.0 during=1.1 after=1.0 target_rc=0 target_hung=0\n"
    "at08 compute_user rc=0 counter_rows=391047 target_done=1 target_aborted=0 target_found=1 target_rc=0 "
    "target_hung=0\n"
    "at08 compute_root rc=0 counter_rows=391647 target_done=1 target_aborted=0 target_found=1 target_rc=0 "
    "target_hung=0\n"
)


def test_at08_oracle_judges_targets_and_root_rows():
    f = o.at_oracle("at08", o.at08)
    v, ev = f(AT08)
    assert (v, sorted(ev["checked"])) == ("PASS", ["rocprof_compute_attach_abort", "root_attach_user_target"])
    # the user's target aborts at exit after a root rocprofv3 --attach --pmc: known only with the temporary-file errors
    v3abort = AT08.replace("after=1.0 target_rc=0 target_hung=0", "after=1.0 target_rc=134 target_hung=0 pkl_errors=2")
    v, ev = f(v3abort)
    assert (v, keys(ev)) == ("FAIL", ["root_attach_user_target"])
    assert "new" not in ev
    v, ev = f(v3abort.replace("pkl_errors=2", "pkl_errors=0"))
    assert "rocprofv3_target:run_failed" in ev["new"]
    abort = AT08.replace(
        "compute_user rc=0 counter_rows=391047 target_done=1 target_aborted=0 target_found=1 target_rc=0",
        "compute_user rc=1 counter_rows=0 target_done=0 target_aborted=2 target_found=1 target_rc=134",
    )
    v, ev = f(abort)
    assert (v, keys(ev)) == ("FAIL", ["rocprof_compute_attach_abort"])
    assert "new" not in ev
    # near miss: abort lines, but the target exited 0 -> not the defect's signature
    v, ev = f(abort.replace("target_rc=134", "target_rc=0"))
    assert v == "FAIL"
    assert "known" not in ev
    for bad, why in (
        (("pmc rc=0 counter_rows=1200", "pmc rc=0 counter_rows=0"), "rocprofv3_attach_--pmc:rc0,rows0"),
        (("after=1.0 target_rc=0 target_hung=0", "after=1.0 target_rc=139 target_hung=0"), "rocprofv3_target:"),
        (("compute_root rc=0 counter_rows=391647", "compute_root rc=1 counter_rows=0"), "rocprof-compute_root_target"),
        (
            (
                "391647 target_done=1 target_aborted=0 target_found=1 target_rc=0",
                "391647 target_done=1 " "target_aborted=0 target_found=1 target_rc=134",
            ),
            "root_target:run_failed",
        ),
        (("391647 target_done=1", "391647 target_done=0"), "root_target_did_not_finish"),
        (
            (
                "391647 target_done=1 target_aborted=0 target_found=1 target_rc=0 target_hung=0",
                "391647 target_done=0 " "target_aborted=0 target_found=1 target_rc=137 target_hung=1",
            ),
            "root_target:hung(",
        ),
    ):
        v, ev = f(AT08.replace(*bad))
        assert v == "FAIL", bad
        assert why in ev["new"], (bad, ev["new"])
    v, ev = f(AT08.splitlines()[0] + "\n")
    assert "no_rocprof-compute_user_target_line" in ev["new"]


PG = "pg mode=CPX gpu_agents=64 \npg layout physical_gpus=8 partitions_per_gpu=8\n"
PG02 = "pg02 run={} partition={} rc=0 hung=0 rows=100 median={} distinct=1 min=1 max=1 top=[]\n"


def test_pg02_compares_the_pair_with_the_solo_run():
    f = o.pg_oracle("pg02")
    ok = PG + PG02.format("solo", 0, 320.0) + PG02.format("pair", 0, 320.0) + PG02.format("pair", 1, 320.0)
    v, ev = f(ok)
    assert (v, ev["medians"]) == ("PASS", "solo0:320.0,pair0:320.0,pair1:320.0")
    v, ev = f(
        ok.replace(
            "run=pair partition=1 rc=0 hung=0 rows=100 median=320.0",
            "run=pair partition=1 rc=0 hung=0 " "rows=100 median=640.0",
        )
    )
    assert (v, ev["new"]) == ("FAIL", "counter_values_differ_from_the_solo_run(320.0):pair1:640.0")
    # a partition whose rocprofv3 crashed, hung or wrote no counter file fails; so does a missing line
    for old, new_, why in (
        (
            "partition=1 rc=0 hung=0 rows=100 median=320.0",
            "partition=1 rc=139 hung=0 rows=0 median=NA",
            "pair1:run_failed",
        ),
        ("partition=1 rc=0 hung=0", "partition=1 rc=137 hung=1", "pair1:hung("),
        (
            "partition=1 rc=0 hung=0 rows=100 median=320.0",
            "partition=1 rc=0 hung=0 rows=0 median=NA",
            "pair1:no_counter_rows",
        ),
    ):
        v, ev = f(ok.replace(old, new_))
        assert v == "FAIL", why
        assert why in ev["new"], (why, ev["new"])
    v, ev = f("".join(ln + "\n" for ln in ok.splitlines() if "partition=1" not in ln))
    assert "pair1:no_line" in ev["new"]
    spx = "pg mode=SPX gpu_agents=8 \npg layout physical_gpus=8 partitions_per_gpu=1\n"
    assert f(spx + PG02.format("solo", 0, 320.0))[0] == "SKIP_UNSUPPORTED"


def test_pg03_and_pg04_oracles():
    pg03_oracle = o.pg_oracle("pg03")
    agg = (
        "pg03 victims alone: sibling=1.0 other_gpu=1.0 sibling_rc=0 other_gpu_rc=0 (partitions 1 and 8)\n"
        "pg03 aggressor=sys buslocks_5s=10 victim_sibling=1.1 victim_other_gpu=1.0 victim_sibling_rc=0 "
        "victim_other_gpu_rc=0 aggressor_rc=running\n"
    )
    assert pg03_oracle(PG + agg)[0] == "PASS"
    assert pg03_oracle(PG)[0] == "INFRA_ERROR"
    pg04_oracle = o.pg_oracle("pg04")
    line = "pg04 visible={v} mode={m} rc={rc} hung={h} first_step_s=0.004 wall=5.4 maxrss_mb=480 done=1\n"
    runs = [(v, m) for v in (1, 8, 64) for m in ("bare", "kernel", "pcs")]
    ok = PG + "".join(line.format(v=v, m=m, rc=0, h=0) for v, m in runs)
    v, ev = pg04_oracle(ok)
    assert (v, ev["maxrss_mb_64_pcs"]) == ("PASS", 480)
    v, ev = pg04_oracle(ok.replace("visible=8 mode=pcs rc=0 hung=0", "visible=8 mode=pcs rc=137 hung=1"))
    assert v == "FAIL"
    assert ev["new"].startswith("profiled_run_failed:visible8_pcs:hung(")
    v, ev = pg04_oracle(ok.replace("visible=1 mode=bare rc=0", "visible=1 mode=bare rc=1"))
    assert (v, ev["reason"]) == ("INFRA_ERROR", "unprofiled_run_failed:visible1_bare:control_failed(exit_1)")
    v, ev = pg04_oracle(ok.replace("visible=64 mode=kernel rc=0 hung=0 ", "visible=64 mode=kernel "))
    assert "visible64_kernel:no_exit_status" in ev["new"]


EVW = (
    "== {m} pid=1  per-thread CPU% over 2 s (top 5)\n   101      evwait            99.0%\n== {m} end rc={rc} hung={h}\n"
)


def test_evwait_threads_oracle():
    ok = "".join(EVW.format(m=m, rc=0, h=0) for m in ("bare", "kernel", "sys", "pmc"))
    v, ev = o.evwait_threads_oracle(ok)
    assert (v, ev["thread_lines"]) == ("PASS", 4)
    v, ev = o.evwait_threads_oracle(ok.replace("== sys end rc=0 hung=0", "== sys end rc=139 hung=0"))
    assert (v, ev["new"]) == ("FAIL", "profiled_benchmark_failed:sys:run_failed(signal_11_(SIGSEGV))")
    v, ev = o.evwait_threads_oracle(ok.replace("== pmc end rc=0 hung=0", "== pmc end rc=137 hung=1"))
    assert ev["new"].startswith("profiled_benchmark_failed:pmc:hung(")
    # a profiled benchmark gone after 3 s is a finding, not INFRA_ERROR; the unprofiled one is INFRA_ERROR
    gone = ok.replace(EVW.format(m="kernel", rc=0, h=0), "== kernel target_not_found rc=134 hung=0\n")
    v, ev = o.evwait_threads_oracle(gone)
    assert (v, ev["new"]) == ("FAIL", "profiled_benchmark_failed:kernel:run_failed(signal_6_(SIGABRT))")
    gone0 = ok.replace(EVW.format(m="kernel", rc=0, h=0), "== kernel target_not_found rc=0 hung=0\n")
    assert o.evwait_threads_oracle(gone0)[1]["new"] == "profiled_benchmark_failed:kernel:gone_after_3s"
    bare = ok.replace(EVW.format(m="bare", rc=0, h=0), "== bare target_not_found rc=1 hung=0\n")
    assert o.evwait_threads_oracle(bare)[0] == "INFRA_ERROR"
    assert o.evwait_threads_oracle("")[0] == "INFRA_ERROR"
    old = "".join(ln + "\n" for ln in ok.splitlines() if " end rc=" not in ln)  # exit status not recorded
    assert o.evwait_threads_oracle(old)[1]["reason"] == "no_mode_end_lines(exit_status_not_recorded)"


H8_END = "[10:00:00] end: hang=0 a_rc=0 a_steps=3000 a_samples=5000 b_runs=40 b_fail=0 dmesg_new_lines=3\n"
H8_HEALTH = "[10:00:05] health rc=0 DONE\n"


def test_h8_oracle():
    assert o.h8_oracle(H8_END + H8_HEALTH)[0] == "PASS"
    assert o.h8_oracle("[x] STOP: possible hang (stall=3)\n" + H8_END + H8_HEALTH)[1]["new"] == "possible_hang"
    assert o.h8_oracle(H8_END)[0] == "INFRA_ERROR"
    assert o.h8_oracle(H8_END.replace("b_runs=40", "b_runs=0") + H8_HEALTH)[0] == "INFRA_ERROR"
    for old, new_, key in (
        ("a_rc=0", "a_rc=139", "a_rc"),
        ("a_samples=5000", "a_samples=0", "a_samples"),
        ("b_fail=0", "b_fail=2", "b_fail"),
    ):
        v, ev = o.h8_oracle(H8_END.replace(old, new_) + H8_HEALTH)
        assert (v, ev["new"]) == ("FAIL", key)
    assert o.h8_oracle(H8_END + H8_HEALTH.replace("rc=0", "rc=1"))[1]["new"] == "health_rc"


DC_PLAIN = (
    "dc plain run1 daemon_rc=0 user_rc=0 daemon[SQ_WAVES: samples=9 monotonic=True total=4864000] "
    "expected_user_waves=4864000 user[n/a]\n"
)
DC_PMC = (
    "dc pmc run1 daemon_rc=0 user_rc=0 daemon[SQ_WAVES: samples=9 monotonic=False total=4864000] "
    "expected_user_waves=4864000 user[SQ_WAVES: n=4000 exact=4000 (100.0%) min=1216 median=1216 max=1216 distinct=1]\n"
)
DC_REV = (
    "dcrev run1 user_rc=0 daemon_rc=0 user_hung=0 daemon_hung=0 user_seconds=seconds=15.8 "
    "user[n=40000 wrong=1 doubles=1 other=0] daemon[SQ_WAVES: samples=918 monotonic=True total=4864000]\n"
)


def test_dc03_judges_user_values_and_exit_status_in_both_orders():
    text = "lab_gfx=gfx942\n" + DC_PLAIN + DC_PMC + DC_REV
    v, ev = o.d_dc(text)
    assert (v, ev["user_pmc_runs"]) == ("PASS", 2)  # restored-wave doubles in the reverse order are allowed
    doubles = DC_PMC.replace(
        "exact=4000 (100.0%) min=1216 median=1216 max=1216 distinct=1",
        "exact=3998 (99.9%) min=1216 median=1216 max=2432 distinct=2",
    )
    assert o.d_dc("lab_gfx=gfx942\n" + DC_PLAIN + doubles + DC_REV)[0] == "PASS"
    for bad, why in (
        (DC_REV.replace("other=0", "other=3"), "dcrev_run1:user_values_wrong:3_of_40000"),
        (
            DC_PMC.replace(
                "exact=4000 (100.0%) min=1216 median=1216 max=1216 distinct=1",
                "exact=3990 (99.8%) min=1000 median=1216 max=1216 distinct=2",
            ),
            "dc_pmc_run1:user_values_wrong:10",
        ),
        (
            DC_PMC.replace("user[SQ_WAVES: n=4000", "user[SQ_WAVES: no_rows] x[n=4000"),
            "dc_pmc_run1:no_user_counter_rows",
        ),
    ):
        lines = [DC_PLAIN, DC_PMC, DC_REV]
        lines = [bad if ln.split()[:2] == bad.split()[:2] else ln for ln in lines]
        v, ev = o.d_dc("lab_gfx=gfx942\n" + "".join(lines))
        assert v == "FAIL", why
        assert why in ev["new"], (why, ev["new"])
    for line, field, why in (
        (DC_PMC, "user_rc=0", "dc_pmc_run1:user_rc139"),
        (DC_PMC, "daemon_rc=0", "dc_pmc_run1:daemon_rc139"),
        (DC_REV, "user_rc=0", "dcrev_run1:user_rc139"),
        (DC_REV, "daemon_rc=0", "dcrev_run1:daemon_rc139"),
    ):
        broken = text.replace(line, line.replace(field, field.replace("=0", "=139")))
        v, ev = o.d_dc(broken)
        assert (v, ev["new"]) == ("FAIL", "profiled_process_failed:" + why)
    v, ev = o.d_dc(text.replace(DC_PLAIN, DC_PLAIN.replace("user_rc=0", "user_rc=1")))
    assert (v, ev["reason"]) == ("INFRA_ERROR", "unprofiled_user_failed:dc_plain_run1:user_rc1")


def test_dc_plain_judges_both_exit_statuses():
    assert o.dc_plain("lab_gfx=gfx942\n" + DC_PLAIN)[0] == "PASS"
    v, ev = o.dc_plain("lab_gfx=gfx942\n" + DC_PLAIN.replace("daemon_rc=0", "daemon_rc=134"))
    assert (v, ev["new"]) == ("FAIL", "device-counting_session_failed:dc_plain_run1:daemon_rc134")
    v, ev = o.dc_plain("lab_gfx=gfx942\n" + DC_PLAIN.replace("user_rc=0", "user_rc=1"))
    assert (v, ev["reason"]) == ("INFRA_ERROR", "unprofiled_user_failed:dc_plain_run1:user_rc1")


def test_c12_exit_crash_after_the_counter_rows_fails():
    v, ev = o.g_c12("lab_gfx=gfx942\n" + STRIX_NONE + STRIX_NONE.replace("neighbour=none rc=0", "neighbour=churn rc=0"))
    assert v == "PASS"
    crash = STRIX_NONE.replace("neighbour=none rc=0", "neighbour=churn rc=139")
    v, ev = o.g_c12("lab_gfx=gfx942\n" + STRIX_NONE + crash)
    assert (v, ev["new"]) == ("FAIL", "--pmc_run_exit_status:churn:signal 11 (SIGSEGV)")


def test_g_measure_unprofiled_failure_and_profiled_hang_or_early_death():
    f = o.g_measure("fp mode=", ["vram_mib"])
    ok = "fp mode=none rc=0 vram_mib=40\nfp mode=kt rc=0 vram_mib=50\n"
    assert f(ok)[0] == "PASS"
    v, ev = f(ok.replace("fp mode=none rc=0", "fp mode=none rc=1"))
    assert (v, ev["reason"]) == ("INFRA_ERROR", "unprofiled_run_failed:none:rc1")
    v, ev = f(ok.replace("fp mode=kt rc=0 vram_mib=50", "fp mode=kt rc=137 hung=1"))
    assert (v, ev["new"]) == ("FAIL", "kt:hung")
    v, ev = f(ok.replace("fp mode=kt rc=0 vram_mib=50", "fp mode=kt target not found"))
    assert (v, ev["new"]) == ("FAIL", "kt:program_gone_before_it_was_measured")
    v, ev = f(ok.replace("fp mode=none rc=0 vram_mib=40", "fp mode=none target not found"))
    assert v == "INFRA_ERROR"


GDB_PLAIN = "gdb target=plain gdb_rc=0 target_rc=0 steps=3061 samples=0 agents=8 enable_debug_failed=0 gdb_says=[]\n"
GDB_PCS = "gdb target=pcs gdb_rc=0 target_rc=0 steps=2759 samples=4661 agents=0 enable_debug_failed=1 gdb_says=[]\n"
GDB_LAUNCH = "gdb target=launch_under_gdb gdb_rc=0 steps=0 samples=0 not_supported=1 names_debugger=0 gdb_says=[]\n"


def test_g_gdb_profiled_early_death_and_exit_statuses():
    v, ev = o.g_gdb(GDB_PLAIN + GDB_PCS + GDB_LAUNCH)
    assert (v, keys(ev)) == ("FAIL", ["pcs_under_debugger_message"])
    assert "new" not in ev
    v, ev = o.g_gdb(GDB_PLAIN + GDB_PCS + GDB_LAUNCH.replace("gdb_rc=0", "gdb_rc=137"))
    assert ev["new"] == "launch_under_gdb_time_limit_(rc_137)"
    v, ev = o.g_gdb(GDB_PLAIN + GDB_PCS.replace("target_rc=0", "target_rc=139") + GDB_LAUNCH)
    assert "attach_under_pc_sampling" in ev["new"]
    v, ev = o.g_gdb(GDB_PLAIN + "gdb target=pcs target_found=0\n" + GDB_LAUNCH)
    assert v == "FAIL"
    assert ev["new"].startswith("pc-sampled_target_gone_before_rocgdb_attached")
    assert o.g_gdb("gdb target=plain target_found=0\n" + GDB_PCS)[0] == "INFRA_ERROR"


def test_ob05_hung_victim_is_a_finding():
    v, ev = o.g_evict(EVICT.format(80, 72).replace("victim_rc=0", "victim_rc=137 victim_hung=1"))
    assert (v, ev["new"]) == ("FAIL", "profiled_victim_hung(killed_at_its_time_limit)")


def test_at03_every_cycle_must_attach():
    lines = [
        f"at03 cycle={i} rc={1 if i == 7 else 0} rss_kb={1000 * i}->{1000 * i + 10} steps_during=900 "
        f"kernels={0 if i == 7 else 5000}\n"
        for i in range(1, 21)
    ]
    v, ev = o.at_oracle("at03", o.at03)("".join(lines))
    assert (v, ev["new"]) == ("FAIL", "attach_cycles_failed_1_of_20:c7:rc1/k0")
    assert ev["cycles_attached_with_records"] == 19
    # the growth is measured over the cycles that attached only: a refused cycle with a large step does not count
    lines[6] = "at03 cycle=7 rc=1 rss_kb=7000->9000 steps_during=900 kernels=0\n"
    v, ev = o.at_oracle("at03", o.at03)("".join(lines))
    assert ev["rss_growth_kb_per_cycle_median"] == 10
    assert "known" not in ev


def test_churn_hung_victim():
    rows = []
    for nb in ("none", "plain", "sys"):
        for vv in ("pmc", "kt", "self"):
            rows.append(
                f"churn neighbour={nb} victim={vv} run1 rc=0 hung=0 neighbour_processes=5 n=8000 wrong=0 over_2x=4 "
                "victim_gpu_id=1 nb_pids_on_victim_gpu=0 nb_pids_on_other_gpus=0 attribution=ok"
            )
    assert o.e_churn("\n".join(rows))[0] == "PASS"
    rows[4] = rows[4].replace("rc=0 hung=0", "rc=137 hung=1")  # plain neighbour, kernel-traced victim
    v, ev = o.e_churn("\n".join(rows))
    assert (v, ev["new"]) == ("FAIL", "plain_kt:hung")
    rows[5] = rows[5].replace("rc=0 hung=0", "rc=137 hung=1")  # the no-profiler control
    assert o.e_churn("\n".join(rows))[0] == "INFRA_ERROR"


def test_com01_driver_adds_rounds_exactly_when_the_verdict_straddles():
    """The node-side round rule (gpu8_tests.straddling) and the controller's verdict (_rounds through com01_oracle)
    agree on random rounds; the oracle uses the per-look level the driver's header names."""
    import random

    sys.path.insert(0, str(pathlib.Path(o.__file__).parent / "drivers"))
    import gpu8_tests as g8

    from tests.e2e.profiler import _rounds

    rng = random.Random(7)
    agree = 0
    for _ in range(200):
        n = rng.randint(3, 8)
        cost = rng.uniform(0, 10)
        noise = rng.uniform(0.001, 0.05)
        done: dict = {}
        jobs = []
        for r in range(1, n + 1):
            b = 100 * (1 + rng.gauss(0, noise))
            p = b / (1 + cost / 100) * (1 + rng.gauss(0, noise))
            done[("none", r)] = (0, {33554432: b})
            done[("sys", r)] = (0, {33554432: p})
            jobs += [
                {"mode": "none", "round": r, "bw": b, "_looks": 4},
                {"mode": "sys", "round": r, "bw": p, "_looks": 4},
            ]
        drv = bool(g8.straddling(done, 4))
        st = _rounds.evaluate(jobs, "none", "sys", "bw", g8.COM01_LIMIT, kind="rate")["state"]
        assert drv == (st == "band"), (n, cost, noise, st)
        agree += 1
    assert agree == 200
    assert (g8.COM01_LIMIT, g8.COM01_LARGE) == (o.COM01_LIMIT, o.COM01_LARGE)
    # the oracle reads the looks from the header (more looks: a wider interval)
    base = _com01({"sys": (95.2, 198.0)}, jitter=0.01)
    one = o.com01_oracle(base)[1]["sys_worst_ci_32MB_up"]
    four = o.com01_oracle(base.replace("com01 seed=1 ", "com01 seed=1 rounds=5..8 looks=4 "))[1]
    assert four["interval_looks"] == 4
    lo1, hi1 = (float(x) for x in one.split("@")[0].split(".."))
    lo4, hi4 = (float(x) for x in four["sys_worst_ci_32MB_up"].split("@")[0].split(".."))
    assert lo4 < lo1
    assert hi4 > hi1


def test_com01_round_cap(monkeypatch):
    sys.path.insert(0, str(pathlib.Path(o.__file__).parent / "drivers"))
    import gpu8_tests as g8

    monkeypatch.delenv("ROCM_TEST_PROFILER_MAX_ROUNDS", raising=False)
    assert g8.com01_cap() == 8
    monkeypatch.setenv("ROCM_TEST_PROFILER_MAX_ROUNDS", "3")
    assert g8.com01_cap() == 5  # never below the fixed rounds
    monkeypatch.setenv("ROCM_TEST_PROFILER_MAX_ROUNDS", "12")
    assert g8.com01_cap() == 12


def test_bounded_wait_kills_a_hung_run():
    import subprocess
    import time

    sys.path.insert(0, str(pathlib.Path(o.__file__).parent / "drivers"))
    import waits

    p = subprocess.Popen(["sh", "-c", "sleep 30 & sleep 30; wait"], start_new_session=True)
    t0 = time.monotonic()
    assert waits.wait_or_kill(p, 0.5) == (waits.HUNG_RC, 1)
    assert time.monotonic() - t0 < 30
    assert waits.wait_or_kill(subprocess.Popen(["sh", "-c", "exit 3"]), 30) == (3, 0)


def test_no_finding_number_identifiers_in_the_node_cases():
    import re

    root = pathlib.Path(o.__file__).parent
    for f in [root / "_oracles_node.py", root / "_cases_node.py", *sorted((root / "drivers").glob("*.py"))]:
        assert not re.search(r"\bf[0-9]{1,3}_", f.read_text()), f.name

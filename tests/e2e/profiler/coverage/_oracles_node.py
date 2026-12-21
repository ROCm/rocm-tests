# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Oracles of the feature-coverage cases that need root, several GPUs or the whole node (same conventions as
``_oracles.py``: ``(verdict, evidence)``, known defects in ``evidence["known"]``, new failures in ``evidence["new"]``).
"""

from __future__ import annotations

from collections.abc import Callable
import re

from tests.common.profiler.node_helper import exit_status
from tests.e2e.profiler import _rounds as rounds
from tests.e2e.profiler.coverage._oracles import checked, known, kv, med, none_found, not_applicable, reported, rows


def d_tcc(text: str):
    if "tcc unsupported_counters=" in text:
        return "SKIP_UNSUPPORTED", {"reason": "no_L2_request_counter_on_this_gpu"}
    r = [(ln, d) for ln, d in rows(text, "tcc ") if "skipped=" not in ln]
    if not r:
        return none_found("tcc")
    failed = [f"{ln.split()[1]}_{ln.split()[2]}:{exit_status.describe(d.get('rc'))}" for ln, d in r if d.get("rc") != 0]
    if failed:  # the user's --pmc run is the profiled process in every mode (the neighbour is unprofiled and killed)
        return "FAIL", {"new": "profiled_--pmc_run_failed:" + ",".join(failed)}

    def mode_req(tag):
        rx = r"(?:TCC_REQ_sum|GL2C_REQ): n=\d+ min=\d+ median=(\d+)"
        return med([int(m.group(1)) for ln, d in r if f"tcc {tag} " in ln for m in [re.search(rx, ln)] if m])

    solo, same, other = mode_req("solo"), mode_req("nb_same"), mode_req("nb_other")
    other_skipped = "tcc nb_other skipped=" in text
    ev = {
        "tcc_req_median_solo": solo,
        "nb_same_gpu": same,
        "nb_other_gpu": "not_run(one_gpu)" if other_skipped else other,
    }
    if solo is None:
        return "INFRA_ERROR", dict(ev, reason="no_L2_request_values_without_a_neighbour")
    if solo == 0:  # equal zeros prove nothing (RDNA at a perf level other than profile_standard reads some blocks as 0)
        return "INFRA_ERROR", dict(ev, reason="L2_request_counter_reads_0_without_a_neighbour")
    ok = same == solo and (other_skipped or other == solo)
    return ("PASS" if ok else "FAIL"), (ev if ok else dict(ev, new="neighbour_changed_the_L2_request_count"))


def _daemon_total(line: str):
    m = re.search(r"daemon\[SQ_WAVES:.*?total=(\d+)", line)
    return int(m.group(1)) if m else None


def _dc_tag(line: str) -> str:
    """'dc_<mode>_run<r>' or 'dcrev_run<r>' of a device-counting line."""
    w = line.split()
    return f"dc_{w[1]}_{w[2]}" if w[0] == "dc" else f"dcrev_{w[1]}"


def user_values_problem(line: str) -> str:
    """'' when the user's --pmc SQ_WAVES values on a device-counting line are right, else what is wrong. Right: every
    dispatch exact, or only exact values and twice the exact value (a dispatch preempted once counts its restored waves
    again: the documented SQ_WAVES definition). 'dc' lines carry ``user[SQ_WAVES: n= exact= min= median= max=
    distinct=]``, 'dcrev' lines ``user[n= wrong= doubles= other=]``."""
    m = re.search(r"user\[([^\]]*)\]", line)
    u = kv(m.group(1)) if m else {}
    if not m or "no_rows" in m.group(1) or not u.get("n"):
        return "no_user_counter_rows"
    if "other" in u:  # dcrev: wrong values that are not doubles
        return f"user_values_wrong:{u['other']}_of_{u['n']}" if u.get("other") else ""
    n, exact, lo, hi, dist = (u.get(k) for k in ("n", "exact", "min", "max", "distinct"))
    if exact == n:
        return ""
    if dist == 2 and isinstance(lo, int | float) and hi == 2 * lo and u.get("median") == lo and exact:
        return ""  # exact values plus restored-wave doubles
    return f"user_values_wrong:{n - (exact or 0)}_of_{n}_not_exact(min={lo},max={hi},distinct={dist})"


def d_dc(text: str):
    """Device counting next to a user's --pmc in both start orders (session first: 'dc pmc', user first: 'dcrev'): the
    session total within 5% of the waves launched, the user's --pmc values exact (restored-wave doubles allowed,
    ``user_values_problem``), every profiled process (the user's --pmc, the root session) exits 0. The unprofiled
    user next to the session ('dc plain') is the control: its failure is INFRA_ERROR."""
    r = rows(text, "dc ")
    rev = [(ln, d) for ln, d in rows(text, "dcrev run") if "timeline" not in ln]
    if not r and not rev:
        return none_found("dc")
    plain = med([_daemon_total(ln) for ln, d in r if " plain " in ln])
    pmc = med([_daemon_total(ln) for ln, d in r if " pmc " in ln])
    exp = med([d.get("expected_user_waves") for ln, d in r])
    rev_tot = med([_daemon_total(ln) for ln, d in rev])
    ev = {
        "daemon_total_plain": plain,
        "daemon_total_with_user_pmc": pmc,
        "daemon_total_reverse_order": rev_tot,
        "expected": exp,
    }
    ctl = [f"{_dc_tag(ln)}:user_rc{d.get('user_rc')}" for ln, d in r if " plain " in ln and d.get("user_rc") != 0]
    if ctl:
        return "INFRA_ERROR", dict(ev, reason="unprofiled_user_failed:" + ",".join(ctl))
    exits = [
        f"{_dc_tag(ln)}:{who}_rc{d.get(f'{who}_rc')}"
        for ln, d in [*r, *rev]
        for who in ("daemon", "user")
        if d.get(f"{who}_rc") != 0 and not (who == "user" and " plain " in ln)
    ]
    if exits:
        return "FAIL", dict(ev, new="profiled_process_failed:" + ",".join(exits))
    if plain is None or not exp:
        return "INFRA_ERROR", dict(ev, reason="device-counter_daemon_gave_no_total_next_to_an_unprofiled_user")
    unmet, pev = rdna_precondition(text)
    if unmet:
        return precondition_verdict(ev, pev)
    blind = no_counting_privilege(text, plain, exp)
    if blind:
        return "SKIP_UNSUPPORTED", dict(ev, **blind)
    users = [(ln, d) for ln, d in r if " pmc " in ln] + rev
    wrong = [f"{_dc_tag(ln)}:{p}" for ln, d in users for p in [user_values_problem(ln)] if p]
    ev["user_pmc_runs"] = len(users)
    ok = pmc is not None and abs(pmc - exp) / exp < 0.05 and (rev_tot is None or abs(rev_tot - exp) / exp < 0.05)
    ev |= pev | rdna_zero(plain, exp, pev)
    checked(ev, "concurrent_counter_sessions")
    if not ok and "new" not in ev:
        low = [n for n, x in (("with_user_pmc", pmc), ("reverse_order", rev_tot)) if x is not None and x < 0.95 * exp]
        if low:
            known(ev, "concurrent_counter_sessions", "daemon_total_low_next_to_a_user's_--pmc:" + ",".join(low))
        else:
            ev["new"] = "daemon_total_not_the_waves_launched"
    if wrong:
        ev["new"] = ",".join(x for x in (ev.get("new"), "user_--pmc_values_wrong:" + ",".join(wrong)[:300]) if x)
    return ("PASS" if ok and not wrong else "FAIL"), ev


def e_churn(text: str):  # noqa: C901 - per-neighbour bookkeeping, as the driver prints it
    """Same-GPU neighbours (plain, sys) preempt the victim through KFD run-list updates: hardware-scheduler design,
    measured only. A neighbour on another GPU (other) has no queue on the victim's GPU, so the victim must not stall:
    more than 10 kernels over 2x the median above the no-neighbour run is the known cross-GPU defect, judged on the
    kernel-traced victim and on the no-profiler control (self_time: dispatch times measured on the GPU), so the result
    does not depend on the profiler. The neighbour's queues are attributed per GPU from KFD sysfs: an 'other' neighbour
    seen with a queue on the victim's GPU makes the cross-GPU judgement INCONCLUSIVE. Doubled SQ_WAVES of preempted
    dispatches are the documented counter definition (restored waves count)."""
    r = rows(text, "churn ")
    if not r:
        return none_found("churn")
    ev: dict = {}
    nbs = ("none", "plain", "sys") + (("other",) if any("neighbour=other " in ln for ln, d in r) else ())
    for nb in nbs:
        ev[f"pmc_wrong_{nb}"] = med([d.get("wrong") for ln, d in r if f"neighbour={nb} victim=pmc" in ln])
        ev[f"kt_over2x_{nb}"] = med([d.get("over_2x") for ln, d in r if f"neighbour={nb} victim=kt" in ln])
        ev[f"self_over2x_{nb}"] = med([d.get("over_2x") for ln, d in r if f"neighbour={nb} victim=self" in ln])
    for nb in nbs[1:]:
        att = [d for ln, d in r if d.get("neighbour") == nb and d.get("attribution") == "ok"]
        if att:
            ev[f"nb_pids_on_victim_gpu_{nb}"] = max(d.get("nb_pids_on_victim_gpu") or 0 for d in att)
            ev[f"nb_pids_on_other_gpus_{nb}"] = max(d.get("nb_pids_on_other_gpus") or 0 for d in att)
    if not any(d.get("attribution") == "ok" for ln, d in r):
        ev["attribution"] = next((d["attribution"] for ln, d in r if "attribution" in d), "not_recorded")
    no_self = next(
        (ln for ln in text.splitlines() if ln.startswith("churn ") and "victim=self" in ln and "skipped=" in ln), None
    )
    failed = [
        f"{d.get('neighbour')}_{d.get('victim')}:{'hung' if d.get('hung') else 'rc' + str(d.get('rc'))}"
        for ln, d in r
        if d.get("rc") not in (0, None) or d.get("hung")
    ]
    if any(f.split(":")[0].endswith("_self") for f in failed):
        return "INFRA_ERROR", dict(ev, reason="self-timed_victim_failed_without_a_profiler:" + ",".join(failed[:6]))
    if failed:
        return "FAIL", dict(ev, failed=",".join(failed[:6]), new=",".join(failed[:6]))
    if no_self:
        return "INFRA_ERROR", dict(ev, reason="no_self-timed_victim:" + str(kv(no_self).get("skipped", "?")))
    missing = [k for k, v in ev.items() if v is None]
    if missing:
        return "INFRA_ERROR", dict(ev, reason="victim_runs_without_values:" + ",".join(missing))
    if "other" not in nbs:
        return "PASS", dict(ev, kind="measurement", other_gpu_neighbour="not_run(no_second_gpu)")
    if ev.get("nb_pids_on_victim_gpu_other"):
        return "INCONCLUSIVE", dict(ev, reason="other-GPU_neighbour_had_queues_on_the_victim's_GPU(attribution)")
    checked(ev, "cross_gpu_process_exit_stall")
    traced = ev["kt_over2x_other"] > ev["kt_over2x_none"] + 10
    plain = ev["self_over2x_other"] > ev["self_over2x_none"] + 10
    if traced or plain:
        ev["without_profiler"] = "reproduced" if plain else "not_reproduced(kernel-traced_victim_only)"
        return "FAIL", known(
            ev, "cross_gpu_process_exit_stall", "process_start_or_exit_on_another_GPU_stalls_the_victim"
        )
    return "PASS", dict(ev, kind="measurement")


# partly preempted dispatches with another net wave count tolerated per dispatch (8 of 8,000)
CHURN_PARTIAL_SHARE = 0.001


def g_c12(text: str):  # noqa: C901 - per-neighbour bookkeeping, as the driver prints it
    """SQ_WAVES counts restored waves again on a preempted dispatch: the ROCm counter reference defines it that way
    ("including both new and restored wavefronts"), so doubled values are recorded, not judged. Judged: SQ_WAVES -
    SQ_WAVES_RESTORED is the kernel's wave count on every dispatch that ran whole or was preempted once (SQ_WAVES 1x or
    2x; else new). A dispatch preempted part-way or more than once (another SQ_WAVES value; 0-3 per 8,000 seen) is
    reported; only more of those with a wrong net count than CHURN_PARTIAL_SHARE of the dispatches fails. The
    preemptions come from the same-GPU neighbour's run-list updates (by design); doubles without a neighbour mean
    another preemption source (reported; the idle check catches other processes)."""
    r = rows(text, "c12 ")
    if not r:
        return none_found("c12")
    seen = {d.get("neighbour"): d for ln, d in r}
    gone = [nb for nb in ("none", "churn") if nb not in seen or not seen[nb].get("dispatches")]
    if gone:
        crashed = [nb for nb in gone if nb in seen and seen[nb].get("rc") not in (0, None)]
        if crashed:
            why = "--pmc_run_failed:" + ",".join(f"{nb}:rc{seen[nb].get('rc')}" for nb in crashed)
            return "FAIL", {"reason": why, "new": why}
        return "INFRA_ERROR", {"reason": "no_counter_rows:" + ",".join(gone)}
    ev: dict = {}
    exit_bad = [f"{d.get('neighbour')}:{exit_status.describe(d.get('rc'))}" for ln, d in r if d.get("rc") != 0]
    if exit_bad:  # counter rows written, then a crash at exit: still a profiler finding
        ev["new"] = "--pmc_run_exit_status:" + ",".join(exit_bad)
    ev |= {f"{d.get('neighbour')}_doubled": d.get("doubled") for ln, d in r}
    ev |= {f"{d.get('neighbour')}_explained": d.get("doubled_and_restored") for ln, d in r}
    ev |= {f"{d.get('neighbour')}_net_waves_wrong": d.get("net_waves_wrong") for ln, d in r}
    ev |= {f"{d.get('neighbour')}_partly_or_repeatedly_preempted": d.get("partial") for ln, d in r if "partial" in d}
    ev["every_double_has_restored_waves"] = all(d.get("doubled") == d.get("doubled_and_restored") for ln, d in r)
    if any((d.get("doubled") or 0) > 0 for ln, d in r):
        ev["doubled_sq_waves"] = "documented(restored_waves_count;ROCm_counter_reference)"
        ev["preemption"] = "same-GPU_neighbour_run-list_update(by_design)"
    net_bad, allowed = [], []
    for _ln, d in r:
        nb, wrong = d.get("neighbour"), d.get("net_waves_wrong")
        if not isinstance(wrong, int) or wrong == 0:
            continue
        whole = d.get("net_wrong_whole", wrong)
        part = wrong - whole if isinstance(whole, int) else 0
        limit = max(1, int(CHURN_PARTIAL_SHARE * (d.get("dispatches") or 0)))
        if whole:
            net_bad.append(f"{nb}:{whole}_whole_dispatches")
        if part > limit:
            net_bad.append(f"{nb}:{part}_partly_preempted_dispatches(over_{limit})")
        elif part:
            allowed.append(f"{nb}:{part}_of_{d.get('dispatches')}")
    if allowed:
        reported(ev, "partly preempted dispatches with another net wave count: " + ",".join(allowed))
    gfx = re.search(r"^lab_gfx=(\S*)", text, re.M)
    if gfx and gfx.group(1).startswith("gfx1"):
        checked(ev, "rdna_restored_waves_zero")
    else:
        not_applicable(ev, "rdna_restored_waves_zero", "RDNA (gfx1x) only")
    if net_bad and c12_rdna_restored_zero(text, r):
        known(ev, "rdna_restored_waves_zero", ",".join(net_bad))
    elif net_bad:
        why = "SQ_WAVES-SQ_WAVES_RESTORED_not_the_kernel_waves:" + ",".join(net_bad)
        ev["new"] = ",".join(x for x in (ev.get("new"), why) if x)
    return ("FAIL" if net_bad or exit_bad else "PASS"), ev


def c12_rdna_restored_zero(text: str, r) -> bool:
    """The RDNA form of the restored-waves defect: on gfx1x a preempted dispatch counts its waves again in SQ_WAVES
    while SQ_WAVES_RESTORED reads 0. Signature, on every c12 line with a wrong net count: an RDNA target, no dispatch
    with restored waves (with_restored=0), the kernel's wave count printed (waves=) and every wrong net value above it
    (net_wrong_values lists the smallest values first). Anything else stays new."""
    gfx = re.search(r"^lab_gfx=(\S*)", text, re.M)
    if not (gfx and gfx.group(1).startswith("gfx1")):
        return False
    bad = [(ln, d) for ln, d in r if isinstance(d.get("net_waves_wrong"), int) and d["net_waves_wrong"] > 0]
    for ln, d in bad:
        w = d.get("waves")
        m = re.search(r"net_wrong_values=\[([^\]]*)\]", ln)
        vals = [float(x) for x in re.findall(r"\((-?\d+(?:\.\d+)?), \d+\)", m.group(1) if m else "")]
        if d.get("with_restored") != 0 or not isinstance(w, int) or not vals or min(vals) <= w:
            return False
    return bool(bad)


def unavailable_gate(prefix: str, oracle: Callable) -> Callable:
    """*oracle*, unless the driver logged '<prefix> unavailable why=[...]' (KFD sysfs lists host pids, which a child pid
    namespace does not see): then the case is not applicable on this node."""

    def f(text: str):
        m = re.search(rf"^{re.escape(prefix)}unavailable why=\[(.*)\]", text, re.M)
        if m:
            return "SKIP_UNSUPPORTED", {"reason": f"{prefix.strip()} cannot be observed on this node: {m.group(1)}"}
        return oracle(text)

    return f


def _broken(ln: str, d: dict) -> str:
    """Why a measurement line's run cannot count ('' when it ended well): hung, a non-zero exit, or its program gone
    before it was measured."""
    if d.get("hung"):
        return "hung"
    if d.get("rc") not in (0, None):
        return f"rc{d.get('rc')}"
    return "program_gone_before_it_was_measured" if re.search(r"target not found|target_found=0", ln) else ""


# modes the batch_g phases run on every GPU (labcommon.Hw.modes drops only pcs, att and spm)
DRV_MODES = ("none", "attach_ready", "kt", "kt_legacy", "sys", "pmc")
FP_MODES = ("none", "attach_ready", "kt", "kt_legacy", "pmc")
PERF_MODES = ("none", "kt", "sys", "pmc")


def g_measure(
    prefix: str, keys: list[str] | None = None, check: Callable | None = None, require: tuple[str, ...] = ()
) -> Callable:
    """A measurement per mode: every mode line needs its *keys*; every mode in *require* (the modes every GPU runs)
    must have been printed at all. A profiled mode that did not exit 0 (rc printed), hung (hung=1) or whose program was
    gone before it could be measured ('target not found') is a failure; the same for the unprofiled mode (none) means
    the test cannot measure: INFRA_ERROR."""

    def f(text: str):
        r = rows(text, prefix)
        if not r:
            return none_found(prefix.strip())
        printed = {d.get("mode") for _ln, d in r}
        absent = [m for m in require if m not in printed]
        if absent:
            return "INFRA_ERROR", {"reason": "modes_not_measured:" + ",".join(absent)}

        bad = [(d.get("mode"), b) for ln, d in r for b in [_broken(ln, d)] if b]
        ctl = [f"{m}:{b}" for m, b in bad if m == "none"]
        if ctl:
            return "INFRA_ERROR", {"reason": "unprofiled_run_failed:" + ",".join(ctl)}
        ev: dict = {}
        empty: list[str] = []
        for ln, d in r:
            tag = d.get("mode") or d.get("target") or d.get("gpus") or d.get("neighbour") or str(len(ev))
            got = [k for k in (keys or []) if k in d]
            for k in got:
                ev[f"{k}_{tag}"] = d[k]
            if keys and not got and not _broken(ln, d):
                empty.append(str(tag))
        failed = [f"{m}:{b}" for m, b in bad]
        if failed:
            return "FAIL", dict(ev, failed=",".join(failed[:6]), new=",".join(failed[:6]))
        if keys and not ev:
            return "INFRA_ERROR", {"reason": "no_measured_values", "modes_without_values": ",".join(empty) or "-"}
        v = "PASS"
        if check:
            v, more = check(r)
            ev.update(more)
        if empty and v == "PASS":  # every mode the driver ran must have its values: a missing one measured nothing
            return "INFRA_ERROR", dict(ev, reason="no_values_for_modes:" + ",".join(empty))
        return v, dict(ev, kind="measurement") if v == "PASS" else ev

    return f


def perf_extra(r):
    bad = [d.get("mode") for ln, d in r if "task-clock" not in d]
    return ("PASS" if not bad else "SKIP_NO_TOOL"), (
        {"reason": "perf_stat_failed(rc255=perf_event_paranoid)"} if bad else {}
    )


def g_pcs2(text: str):
    r = rows(text, "pcs2 ")
    if not r:
        return none_found("pcs2")
    ok = all(
        d.get("rc_a") == 0 and d.get("rc_b") == 0 and (d.get("samples_a") or 0) > 0 and (d.get("samples_b") or 0) > 0
        for ln, d in r
    )
    ev = {f"{d.get('gpus')}_samples": f"{d.get('samples_a')}/{d.get('samples_b')}" for ln, d in r}
    return ("PASS" if ok else "FAIL"), (ev if ok else dict(ev, new="a_PC-sampling_process_got_no_samples_or_failed"))


def g_evict(text: str):
    """Queue evictions under device-memory pressure: when the driver evicted queues (its evict_q count is node-wide,
    so it is no exact reference for one process), the victim's --kfd-trace must hold queue records; both counts are
    reported. A victim that did not finish under the profiler fails (also one the driver killed at its time limit:
    victim_hung=1)."""
    r = rows(text, "evict ")
    if not r:
        return none_found("evict")
    ln, d = r[-1]
    regions = dict(re.findall(r"\('(KFD_[A-Z_]+)', (\d+)\)", ln))
    drv = re.search(r"driver=\[([^\]]*)\]", ln)
    evq = re.search(r"\bevict_q=(\d+)", drv.group(1)) if drv else None
    evict_q = int(evq.group(1)) if evq else None
    ev: dict = {
        "victim_rc": d.get("victim_rc"),
        "driver_evict_q_node_wide": evict_q,
        "kfd_queue_records": int(regions.get("KFD_QUEUE", 0)),
        "kfd_event_queue_records": int(regions.get("KFD_EVENT_QUEUE", 0)),
    }
    if d.get("victim_hung"):  # the driver killed the profiled victim at its time limit
        return "FAIL", dict(ev, new="profiled_victim_hung(killed_at_its_time_limit)")
    if not re.search(r"victim=\[[^\]]*READY", ln):
        return "INFRA_ERROR", dict(ev, reason="victim_never_allocated(READY_missing)")
    if d.get("hog_rc") != 0:
        return "INFRA_ERROR", dict(ev, reason=f"memory_hog_failed(rc={d.get('hog_rc')})")
    if evict_q is None:
        return "INFRA_ERROR", dict(ev, reason="driver_eviction_count_missing(bpftrace)")
    if d.get("victim_rc") != 0 or not re.search(r"victim=\[[^\]]*DONE", ln):
        return "FAIL", dict(ev, new=f"profiled_victim_did_not_finish(rc={d.get('victim_rc')})")
    if evict_q == 0:
        return "INCONCLUSIVE", dict(ev, reason="the_driver_evicted_no_queue(no_memory_pressure_reached)")
    if not ev["kfd_queue_records"]:
        return "FAIL", dict(ev, new=f"driver_evicted_queues_{evict_q}_times_and_kfd_trace_has_no_queue_record")
    return "PASS", ev


def g_dyndbg(text: str):
    """The kernel log is node-wide: the run without a profiler is the control (its rc and its event-limit lines). KFD's
    pr_debug lines reach the log only with the dynamic-debug rule enabled: without it nothing can be observed
    (BLOCKED). The case's restore step after the driver prints ``dyndbg_restore rule_off=0|1``: reported, not a run."""
    m = re.search(r"^dyndbg unavailable why=\[(.*)\]", text, re.M)
    if m:
        return "SKIP_BLOCKED", {"reason": f"KFD dynamic debug (kfd_events.c) cannot be enabled here: {m.group(1)}"}
    r = rows(text, "dyndbg mode=")
    if not r:
        return none_found("dyndbg")
    restored = re.findall(r"^dyndbg_restore rule_off=(\d)", text, re.M)
    lim = {
        d.get("mode"): (
            d["limit_reached"] > 0 if isinstance(d.get("limit_reached"), int) else "limit was reached" in ln
        )
        for ln, d in r
    }
    ev: dict = {f"event_limit_hit_{m}": x for m, x in lim.items()}
    if restored:
        ev["dyndbg_rule_restored"] = int(restored[-1])
    none = next((d for ln, d in r if d.get("mode") == "none"), None)
    if none is None or none.get("rc") != 0:
        return "INFRA_ERROR", dict(ev, reason="control_run_without_profiler_missing_or_failed")
    if lim.get("none"):
        return "INFRA_ERROR", dict(ev, reason="event_limit_lines_without_a_profiler(other_GPU_processes_on_the_node?)")
    failed = [f"{d.get('mode')}:rc{d.get('rc')}" for ln, d in r if d.get("rc") != 0]
    checked(ev, "kfd_event_limit")
    if failed:
        ev["new"] = "profiled_run_failed:" + ",".join(failed)
    elif any(lim.get(m) for m in ("kt", "sys")):
        known(ev, "kfd_event_limit", "limit_was_reached_in_a_profiled_run")
    return ("FAIL" if failed or "known" in ev else "PASS"), ev


GDB_NO_PTRACE = (
    "rocgdb cannot attach to a running process here: it printed 'ptrace: Operation not permitted.' and lists no "
    "agents (the kernel refuses to let it trace a process it did not start: Yama ptrace_scope 1 without "
    "CAP_SYS_PTRACE; a container needs --cap-add SYS_PTRACE)"
)


def g_gdb(text: str):  # noqa: C901 - two attach orders, each with its own outcomes
    """rocgdb and PC sampling exclude each other in KFD (EBUSY both ways). The SDK API reference documents that PC
    sampling is not available within ROCgdb. Judged: PC sampling started under rocgdb is refused with a message that
    names the debugger (known: rocprofv3 says the configuration is "not supported on any of the agents"). Reported
    only: rocgdb attached to a PC-sampled process prints "enable_debug failed" and lists no agents; a rocgdb timeout or
    a harmed target there is new. Where rocgdb cannot ptrace even the unsampled target (gdb's own refusal line) the
    case is not applicable."""
    r = rows(text, "gdb ")
    if not r:
        return none_found("gdb")
    pcs = next(((ln, d) for ln, d in r if "target=pcs" in ln), ("", {}))
    plain = next(((ln, d) for ln, d in r if "target=plain" in ln), ("", {}))
    launch = next(((ln, d) for ln, d in r if "target=launch_under_gdb" in ln), None)
    lost = [t for t, (ln, d) in (("plain", plain), ("pcs", pcs)) if d.get("target_found") == 0 or not ln]
    if "plain" in lost:
        return "INFRA_ERROR", {"reason": "target_process_not_found:" + ",".join(lost)}
    if lost:  # the PC-sampled target was gone before rocgdb could attach: the profiled run died early
        why = f"pc-sampled_target_gone_before_rocgdb_attached(target_rc={pcs[1].get('target_rc')})"
        return "FAIL", {"reason": why, "new": why}
    if not (plain[1].get("agents") or "AMDGPU Agent" in plain[0]):
        if (plain[1].get("ptrace_denied") or 0) > 0:
            return "SKIP_UNSUPPORTED", {"reason": GDB_NO_PTRACE}
        return "INFRA_ERROR", {"reason": "rocgdb_lists_no_agents_without_pc_sampling"}
    pcs_agents = (pcs[1].get("agents") or 0) > 0 or "AMDGPU Agent" in pcs[0]
    clear = bool(re.search(r"PC sampling|pc.sampling|busy|EBUSY", pcs[0].split("gdb_says=", 1)[-1], re.I))
    ev: dict = {
        "pcs_sees_agents": pcs_agents,
        "refusal_names_pc_sampling": clear,
        "enable_debug_failed": (pcs[1].get("enable_debug_failed") or 0) > 0 or "enable_debug failed" in pcs[0],
        "target_rc": pcs[1].get("target_rc"),
    }
    kn, new = [], []
    if not (pcs_agents or clear):
        if ev["enable_debug_failed"] and pcs[1].get("gdb_rc") != 124 and pcs[1].get("target_rc") == 0:
            reported(ev, "rocgdb attached to a PC-sampled process: 'enable_debug failed', no agents (not judged)")
        else:
            new.append("attach_under_pc_sampling")
    if pcs[1].get("target_rc") not in (0, None) and "attach_under_pc_sampling" not in new:
        new.append(f"pc-sampled_target_{exit_status.describe(pcs[1].get('target_rc')).replace(' ', '_')}")
    if launch:
        _ln, d = launch
        sampled, named = (d.get("samples") or 0) > 0, (d.get("names_debugger") or 0) > 0
        ev.update(
            launch_samples=d.get("samples"),
            launch_names_debugger=named,
            launch_not_supported=(d.get("not_supported") or 0) > 0,
            launch_gdb_rc=d.get("gdb_rc"),
        )
        if d.get("gdb_rc") != 0:  # rocgdb running rocprofv3 exits 0 whatever rocprofv3 decides
            new.append(f"launch_under_gdb_{exit_status.describe(d.get('gdb_rc')).replace(' ', '_')}")
        if not named:
            if sampled:
                new.append("pc_sampling_under_gdb_samples_although_documented_unavailable")
            else:
                (kn if ev["launch_not_supported"] else new).append(
                    "pc_sampling_under_gdb_refused_without_naming_the_debugger"
                )
    checked(ev, "pcs_under_debugger_message")
    if kn:
        known(ev, "pcs_under_debugger_message", ",".join(kn))
    if new:
        ev["new"] = ",".join(new)
    return ("PASS" if not kn and not new else "FAIL"), ev


S06_KNOWN = "collection_period_lost_launches"


def s06_problem(w: str, m: str, d: dict) -> tuple[str, bool] | None:
    """(problem, carries the known period defect's signature) of one s06 run; None when the run ended as its program
    defines success. lcount exits 0 (nothing lost, failed, run twice or idle), 1 (launches lost), 3 (failed
    launches) or 4 (extra kernel runs, or a GPU without launches); sweep 0
    (right result) or 1 (wrong result, or an error before its DONE line). Known signatures, both under --kernel-trace
    --collection-period only: lcount with lost launches and exit 1, and a sweep (single-process RCCL all-reduce) that
    hung. A crash, a missing DONE line, failed launches, a wrong all-reduce result or a hung lcount are new."""
    rc, cp = d.get("rc"), m.startswith("kt_cp")
    rcs = "no_exit_status" if not isinstance(rc, int) else f"rc{rc}"
    if d.get("hung"):
        return "hung", cp and w == "sweep"
    if w == "lcount":
        lost, failed = d.get("lost"), d.get("failed")
        if not isinstance(lost, int):
            return f"crashed({rcs},no_DONE_line)", False
        if lost > 0:
            return f"lost_launches({lost},{rcs})", cp and rc == 1
        if isinstance(failed, int) and failed > 0:
            return f"failed_launches({failed},{rcs})", False
        extra, idle = d.get("extra"), d.get("idle_gpus")
        if isinstance(extra, int) and extra > 0:
            return f"extra_kernel_runs({extra},{rcs})", False
        if isinstance(idle, int) and idle > 0:
            return f"gpus_without_launches({idle},{rcs})", False
        return None if rc == 0 else (f"exit_status({rcs})", False)
    if w == "sweep":
        ok = d.get("result_ok")
        if ok not in (0, 1):
            return f"crashed({rcs},no_DONE_line)", False
        if ok == 0:
            return f"wrong_all-reduce_result({rcs})", False
        return None if rc == 0 else (f"exit_status({rcs})", False)
    return None if rc == 0 else (f"exit_status({rcs})", False)


def s06_oracle(text: str):  # noqa: C901 - per run, then per (workload, mode)
    """Every run of every (workload, mode) the driver was given (its 's06r gpus=' header) must be printed and end as
    its program defines success (``s06_problem``: exit status, DONE line, no hang, right all-reduce result, no lost or
    failed launch). A failing unprofiled (none) run or a missing one is INFRA_ERROR; a failing or missing profiled run
    fails, tagged as the known period defect only on its signature (lost launches with lcount exit 1, a hung sweep,
    both under --kernel-trace --collection-period). The SDK's teardown warning ("Completion monitor retired ...") is
    counted as evidence: it does not name the lost kernel. A sweep the build left out (no RCCL) is reported as not
    run; lcount is judged alone."""
    if "s06r build_failed" in text or "s06r missing=" in text:
        m = re.search(r"s06r (build_failed=\S+|missing=\S+)", text)
        return "INFRA_ERROR", {"reason": m.group(1) if m else "build"}
    hdr = re.search(r"^s06r gpus=\S+ workloads=(.*?) modes=(.*?) runs=(\d+)", text, re.M)
    r = [(ln, d) for ln, d in rows(text, "s06r ") if "mode" in d]
    if not r:
        return none_found("s06r")
    ev: dict = {}
    nr = re.search(r"^s06r not_run=sweep reason=\[([^\]]*)\]", text, re.M)
    if nr:
        reported(ev, f"sweep not run: s06_sweep not built ({nr.group(1)}); lcount judged alone")
        ev["sweep"] = "not_run"
    stat: dict = {}
    for _ln, d in r:
        w, m = d.get("workload", "arp"), d["mode"]
        s = stat.setdefault((w, m), {"n": 0, "bad": [], "known": 0})
        s["n"] += 1
        p = s06_problem(w, m, d)
        if p:
            s["bad"].append(p[0])
            s["known"] += int(p[1])
    want = hdr and int(hdr.group(3))
    if hdr:
        for w in hdr.group(1).split():
            for m in hdr.group(2).split():
                s = stat.setdefault((w, m), {"n": 0, "bad": [], "known": 0})
                if want and s["n"] < want:
                    s["bad"].append(f"{want - s['n']}_of_{want}_runs_missing")
    else:
        ev["header"] = "missing(the_runs_expected_are_unknown)"
    for (w, m), s in sorted(stat.items()):
        ev[f"{w}_{m}"] = f"runs{s['n']},bad{len(s['bad'])}" + (
            f":{';'.join(sorted(set(s['bad'])))[:160]}" if s["bad"] else ""
        )
    tw = [d["teardown_warning"] for ln, d in r if isinstance(d.get("teardown_warning"), int)]
    if sum(tw):
        ev["runs_with_teardown_warning"] = sum(1 for x in tw if x > 0)
    ctl = [
        f"{w}_none:{';'.join(sorted(set(s['bad'])))}" for (w, m), s in sorted(stat.items()) if m == "none" and s["bad"]
    ]
    if ctl:
        return "INFRA_ERROR", dict(ev, reason="unprofiled_run_failed_or_missing:" + ",".join(ctl)[:300])
    if any(m.startswith("kt_cp") for _, m in stat):
        checked(ev, S06_KNOWN)
    kn = [f"{w}_{m}" for (w, m), s in sorted(stat.items()) if s["known"] and len(s["bad"]) == s["known"]]
    new = [f"{w}_{m}" for (w, m), s in sorted(stat.items()) if s["bad"] and len(s["bad"]) > s["known"]]
    # a (workload, mode) with both signature runs and other failures: the signature runs stay known
    kn += [f"{w}_{m}" for (w, m), s in sorted(stat.items()) if s["known"] and len(s["bad"]) > s["known"]]
    if kn:
        known(ev, S06_KNOWN, ",".join(kn))
    if new:
        ev["new"] = ",".join(new)
    return ("FAIL" if kn or new else "PASS"), ev


def busbw(line: str) -> dict:
    """{message size in bytes: bus bandwidth} from a 'size:busbw' list."""
    return {int(s): float(b) for s, b in re.findall(r"\b(\d+):([\d.]+)", line)}


COM01_MODES = ("none", "kernel", "rccl", "kernel_rccl", "sys")
COM01_ROUNDS = 5
COM01_LIMIT = 5.0
COM01_LARGE = 32 << 20
# the records each profiled mode must write: (kernel records, traced API records)
COM01_RECORDS = {"kernel": (True, False), "rccl": (False, True), "kernel_rccl": (True, True), "sys": (True, True)}


def com01_oracle(text: str):  # noqa: C901 - exit status, records and sizes per run, then the bandwidth per size
    """5 rounds (after a discarded warm-up run) of every mode in a seeded random order per round, and more rounds while
    an interval straddles the limit, up to the driver's cap (the driver applies this rule after every round from the
    fifth; its header names the number of looks, which sets the interval level 1 - 0.05 / looks). Every profiled run
    exits 0 over the whole message-size range and writes the records of its mode; at every message size from 32 MB the
    bus bandwidth under each mode within 5% of unprofiled (rate metric, unprofiled / profiled - 1): FAIL when the
    paired interval over the rounds (Student-t on the per-round ratios, ``_rounds``) lies above the limit at any size,
    INCONCLUSIVE when it straddles it at any size, else PASS; baseline runs without a size from 32 MB are INFRA_ERROR
    (nothing to judge). Small-message costs are not judged. No filed issue covers a bandwidth cost: an excess is a new
    finding."""
    r = [(ln, kv(ln)) for ln in text.splitlines() if ln.startswith("com01 mode=")]
    if not r:
        return none_found("com01")
    lk = re.search(r"^com01 seed=\S+ .*\blooks=(\d+)", text, re.M)
    looks = int(lk.group(1)) if lk else 1
    runs = []
    for ln, d in r:
        m = re.search(r"\brun(\d+)\b", ln)
        rnd = int(m.group(1)) if m else 0
        if rnd == 0:
            continue
        rec = re.search(r"\brecords=(\d+),(\d+)", ln)
        runs.append(
            {
                "mode": d["mode"],
                "round": rnd,
                "rc": d.get("rc"),
                "bw": busbw(ln.split(" records=")[-1]),
                "rec": (int(rec.group(1)), int(rec.group(2))) if rec else None,
            }
        )
    base_runs = [x for x in runs if x["mode"] == "none"]
    if len(base_runs) < 3 or any(x["rc"] != 0 or not x["bw"] for x in base_runs):
        return "INFRA_ERROR", {
            "reason": "baseline_all_reduce_failed_or_missing:"
            + (",".join(f"rc{x['rc']}" for x in base_runs) or "no_run")
        }
    sizes = sorted(set.intersection(*[set(x["bw"]) for x in base_runs]))
    if not [s for s in sizes if s >= COM01_LARGE]:
        return "INFRA_ERROR", {
            "reason": f"no_message_size_from_{COM01_LARGE >> 20}MB_in_every_baseline_run:largest="
            + (f"{sizes[-1]}B" if sizes else "none")
        }
    ev: dict = {"rounds": max(x["round"] for x in runs), "interval_looks": looks}
    broken = []
    for m in COM01_MODES[1:]:
        got = [x for x in runs if x["mode"] == m]
        why = [
            f"r{x['round']}:rc{x['rc']}" if x["rc"] != 0 else f"r{x['round']}:sizes_missing"
            for x in got
            if x["rc"] != 0 or not set(sizes) <= set(x["bw"])
        ]
        need_k, need_a = COM01_RECORDS[m]
        why += [
            f"r{x['round']}:no_{'kernel' if need_k and not x['rec'][0] else 'api'}_records"
            for x in got
            if x["rc"] == 0
            and x["rec"] is not None
            and ((need_k and x["rec"][0] <= 0) or (need_a and x["rec"][1] <= 0))
        ]
        if len(got) < len(base_runs):
            why.append(f"{len(got)}_of_{len(base_runs)}_rounds")
        if why:
            broken.append(f"{m}:{'/'.join(why)}")
    if broken:
        return "FAIL", dict(ev, failed=",".join(broken), new="profiled_all_reduce_failed:" + ",".join(broken))
    over, band = [], []
    for m in COM01_MODES[1:]:
        worst = None
        for s in (s for s in sizes if s >= COM01_LARGE):
            jobs = [
                {"mode": x["mode"], "round": x["round"], "bw": x["bw"].get(s), "_looks": looks}
                for x in runs
                if x["mode"] in ("none", m)
            ]
            c = rounds.evaluate(jobs, "none", m, "bw", COM01_LIMIT, kind="rate")
            if worst is None or (c["point"] is not None and c["point"] > worst["point"]):
                worst = dict(c, size=s)
            if c["state"] == "over":
                over.append(f"{m}@{s >> 20}MB:{c['point']}pct[{c['lo']}..{c['hi']}]")
            elif c["state"] in ("band", "invalid"):
                band.append(f"{m}@{s >> 20}MB:{c['text']}")
        if worst:
            ev[f"{m}_worst_rate_overhead_pct_32MB_up"] = worst["point"]
            ev[f"{m}_worst_ci_32MB_up"] = f"{worst['lo']}..{worst['hi']}@{worst['size'] >> 20}MB"
    ev["over_5pct_at_32MB_up"] = ",".join(over) or "-"
    if over:
        return "FAIL", dict(ev, new="bus_bandwidth_cost_over_5pct_at_32MB_up:" + ",".join(over))
    if band:
        return "INCONCLUSIVE", dict(ev, reason="interval_straddles_the_5pct_limit:" + "; ".join(band))
    return "PASS", ev


def at05_oracle(text: str):
    """The all-reduce runs as root like the attach (a root attach to a normal user's target is checked in
    rpo_146_at_02), so any failure here is another attach defect."""
    r = rows(text, "at05 run")
    if not r:
        return none_found("at05")
    if any(d.get("target_found") == 0 for ln, d in r):
        return "INFRA_ERROR", {"reason": "all-reduce_process_not_found_for_the_attach", "runs": len(r)}
    ok = all(d.get("attach_rc") == 0 and d.get("target_rc") == 0 and (d.get("kernels") or 0) > 0 for ln, d in r)
    ev = {
        "runs": len(r),
        "kernels": [d.get("kernels") for ln, d in r],
        "target_owner": r[0][1].get("target_owner", "?"),
    }
    return ("PASS" if ok else "FAIL"), (ev if ok else dict(ev, new="attach_during_all-reduce_failed"))


# ----------------------------------------------------------------------------- attach (at_bm.py)
def at_oracle(tag: str, check: Callable) -> Callable:
    def f(text: str):
        r = rows(text, tag)
        if not r:
            return none_found(tag.strip())
        return check(r, text)

    return f


def achievable_ratio(text: str) -> float:
    """The slowdown a CU mask can give the probe without a profiler: its CUs over the masked CUs (cus / mask_cus of the
    plain run's line); 4 when the line does not tell (the old fixed threshold was 2, half of that)."""
    m = re.search(r"at01 cumask plain:.*?\bcus=(\d+)\b.*?\bmask_cus=(\d+)", text)
    if not m or int(m.group(2)) <= 0:
        return 4.0
    return max(int(m.group(1)) / int(m.group(2)), 1.0)


def at01(r, text):
    rd = {d.get("ready"): d.get("median_ms") for ln, d in r if "median_ms" in d}
    cm = re.findall(r"at01 cumask (attach-ready|plain):.*?ratio=([\d.]+)", text)
    ratios = {k: float(v) for k, v in cm}
    if "plain" not in ratios or "attach-ready" not in ratios:
        return "INFRA_ERROR", {
            "reason": "CU_mask_probe_gave_no_ratio",
            "cumask_ratio_plain": ratios.get("plain"),
            "cumask_ratio_attach_ready": ratios.get("attach-ready"),
        }
    ach = achievable_ratio(text)
    if ach < 2:
        return "SKIP_UNSUPPORTED", {
            "reason": f"CU_mask_covers_most_of_the_GPU(achievable_ratio_{round(ach, 2)})",
            "cumask_ratio_plain": ratios["plain"],
        }
    need = round(ach / 2, 2)
    if ratios["plain"] < need:
        return "SKIP_UNSUPPORTED", {
            "reason": f"CU_mask_has_no_effect_without_a_profiler(ratio_below_{need})",
            "cumask_ratio_plain": ratios["plain"],
        }
    lost = ratios["attach-ready"] < 0.5 * ratios["plain"]
    ev: dict = {
        "cumask_ratio_plain": ratios.get("plain"),
        "cumask_ratio_attach_ready": ratios.get("attach-ready"),
        "step_ms": str(rd).replace(" ", ""),
    }
    checked(ev, "attach_ready_cu_mask")
    if lost:
        known(ev, "attach_ready_cu_mask", "attach-ready_drops_HIP_CU_masks")
    return ("FAIL" if lost else "PASS"), ev


def at02(r, text):
    """Judged: the attach captures where target and rocprofv3 run as the same user. cross_user (root attaches to a
    normal user's target): the target aborting at exit after a capture that worked, with the defect's signature in its
    console (the root-owned attach file it cannot use: pkl_errors > 0), is the known root-attach defect; any other
    failure is new."""
    ev: dict = {
        ln.split()[1]: f"rc{d.get('rocprofv3_rc')}/{d.get('target_rc')}:k{d.get('kernels_traced')}" for ln, d in r
    }
    if any(d.get("target_found") == 0 for ln, d in r):
        lost = ",".join(ln.split()[1] for ln, d in r if d.get("target_found") == 0)
        return "INFRA_ERROR", dict(ev, reason="target_process_not_found:" + lost)

    def ok(d):
        return d.get("rocprofv3_rc") == 0 and d.get("target_rc") == 0 and (d.get("kernels_traced") or 0) > 0

    same = [(ln, d) for ln, d in r if ln.split()[1] != "cross_user"]
    bad = [ln.split()[1] for ln, d in same if not ok(d)]
    cross = next((d for ln, d in r if ln.split()[1] == "cross_user"), None)
    if bad:
        ev["new"] = "same_user_attach_failed:" + ",".join(bad)
    if cross is not None:
        checked(ev, "root_attach_user_target")
    if cross is not None and not ok(cross):
        if (
            cross.get("target_rc") not in (0, None)
            and cross.get("rocprofv3_rc") == 0
            and (cross.get("kernels_traced") or 0) > 0
            and (cross.get("pkl_errors") or 0) > 0
        ):
            known(ev, "root_attach_user_target", "root_attach_makes_a_user's_target_abort_at_exit")
        else:
            # each target has its own new cwd, so a detach abort on the temporary files ("mmap failed") is named with
            # the owner found there, not taken as known
            why = (
                f"cross_user_target_aborted_at_detach(mmap_failed,cwd_dot_owner={cross.get('cwd_dot_owner')})"
                if (cross.get("mmap_errors") or 0) > 0
                else f"cross_user_attach_failed(rocprofv3_rc={cross.get('rocprofv3_rc')},target_rc="
                f"{cross.get('target_rc')},pkl_errors={cross.get('pkl_errors')})"
            )
            ev["new"] = ",".join(x for x in (ev.get("new"), why) if x)
    if not same:
        return "INFRA_ERROR", dict(ev, reason="no_same_user_capture")
    return ("PASS" if "new" not in ev and "known" not in ev else "FAIL"), ev


def at03(r, text):
    """From the second cycle on each attach/detach cycle keeps live heap of about 57 bytes per collected kernel record;
    the first attach costs a one-time 25-46 MB, reported apart. Judged per record, so a GPU that collects fewer records
    per cycle does not pass on the absolute growth alone, and only over cycles that attached (a refused cycle keeps
    nothing). Every cycle must attach (rocprofv3 exit 0) and record kernels: a cycle that does not is new, named."""
    died = "target died" in text
    r = [(ln, d) for ln, d in r if "cycle" in d]
    cyc = [
        (d.get("cycle"), int(m.group(2)) - int(m.group(1)), d.get("kernels") or 0)
        for ln, d in r
        for m in [re.search(r"rss_kb=(\d+)->(\d+)", ln)]
        if m and d.get("rc") == 0 and (d.get("kernels") or 0) > 0
    ]
    later = [(g, k) for c, g, k in cyc if c != 1]
    g_med = med([g for g, k in later])
    per_rec = med([g * 1024 / k for g, k in later if k])
    leak = (g_med or 0) > 256 and (per_rec or 0) > 20
    ev: dict = {
        "cycles": len(r),
        "first_attach_kb": next((g for c, g, k in cyc if c == 1), None),
        "rss_growth_kb_per_cycle_median": g_med,
        "rss_bytes_per_record_median": round(per_rec) if per_rec else per_rec,
        "kernels_per_cycle_median": med([k for g, k in later]),
        "target_died": died,
        "limit": ">256 KB and >20 B per record per cycle (cycles 2-20)",
    }
    attached = [d for ln, d in r if d.get("rc") == 0 and (d.get("kernels") or 0) > 0]
    failed = [
        f"c{d.get('cycle')}:rc{d.get('rc')}/k{d.get('kernels')}"
        for ln, d in r
        if not (d.get("rc") == 0 and (d.get("kernels") or 0) > 0)
    ]
    ev["cycles_attached_with_records"] = len(attached)
    checked(ev, "attach_cycle_heap")
    if leak and not died:
        known(ev, "attach_cycle_heap", "heap_kept_per_attach_cycle")
    if died:
        ev["new"] = "target_died_during_attach_cycles"
    elif not attached:
        ev["new"] = "no_attach_cycle_attached_and_recorded_kernels"
    elif failed:
        ev["new"] = f"attach_cycles_failed_{len(failed)}_of_{len(r)}:" + ",".join(failed[:8])
    return ("FAIL" if died or leak or failed else "PASS"), ev


def at04(r, text):
    """rocprofv3 --attach to the parent of a process tree exits 0 with kernel records from every worker;
    rocprof-sys-attach to one worker exits 0 with kernel records (its attach to the parent, which runs no kernels, is
    reported). Every target and worker of both attaches exits 0 within its limit (a target the driver killed at its
    limit is a hang)."""
    v3 = next((d for ln, d in r if "trace_dirs" in d), {})
    sys_ = {
        m.group(1): {"rc": int(m.group(2)), "kernels": int(m.group(3))}
        for m in re.finditer(r"^at04 sys_(parent|child) rc=(-?\d+) kernels=(\d+)", text, re.M)
    }
    st = next((d for ln, d in r if "sys_target_rc" in d), {})
    workers_traced = (v3.get("trace_dirs") or 0) >= (v3.get("children") or 2)
    child = sys_.get("child", {})
    pf = re.search(r"^at04 rc=.*?per_file=([\d ]*)", text, re.M)
    per_file = [int(x) for x in re.findall(r"\d+", pf.group(1) if pf else "")]
    workers_traced = workers_traced and bool(per_file) and min(per_file) > 0
    ce = re.search(r"^at04 rc=.*?child_exits=\[([^\]]*)\]", text, re.M)
    bad_workers = [x for x in (ce.group(1).split() if ce else []) if not x.endswith(":0/0")]
    ev: dict = {
        "rocprofv3_rc": v3.get("rc"),
        "rocprofv3_trace_dirs": v3.get("trace_dirs"),
        "rocprofv3_kernels_per_worker": ",".join(map(str, per_file)) or "-",
        "rocprofv3_parent_refused": v3.get("parent_refused"),
        "rocprofv3_target_rc": v3.get("target_rc"),
        "rocprof_sys_parent_rc": sys_.get("parent", {}).get("rc"),
        "rocprof_sys_parent_kernels": sys_.get("parent", {}).get("kernels"),
        "rocprof_sys_child_rc": child.get("rc"),
        "rocprof_sys_child_kernels": child.get("kernels"),
        "rocprof_sys_target_rc": st.get("sys_target_rc"),
        "rocprof_sys_gap": "one process per attach; the other workers are not traced",
    }
    if sys_.get("parent", {}).get("rc"):
        reported(ev, "rocprof-sys-attach to the parent (no kernels of its own) exits non-zero (not judged)")
    new = []
    if not v3:
        new.append("no_rocprofv3_attach_line")
    elif v3.get("rc") != 0:
        new.append(f"rocprofv3_attach_{exit_status.describe(v3.get('rc')).replace(' ', '_')}")
    elif not workers_traced:
        new.append("rocprofv3_did_not_trace_every_worker")
    for who, rc, hung in (
        ("rocprofv3_target", v3.get("target_rc"), v3.get("target_hung")),
        ("rocprof-sys_target", st.get("sys_target_rc"), st.get("sys_target_hung")),
    ):
        c = exit_status.judge_exit(rc if isinstance(rc, int) else None, profiled=True, where=who, hung=bool(hung))
        if c:
            new.append(f"{who}:{c.check}({c.detail})".replace(" ", "_"))
    if bad_workers:
        new.append("rocprofv3_target_worker_failed:" + ",".join(bad_workers))
    if not child:
        new.append("no_rocprof-sys_child_attach_line")
    elif child.get("rc") != 0:
        new.append(f"rocprof-sys_child_attach_rc{child.get('rc')}")
    elif not child.get("kernels"):
        new.append("rocprof-sys_child_attach_recorded_no_kernels")
    if new:
        ev["new"] = ",".join(new)
    return ("FAIL" if new else "PASS"), ev


def at07(r, text):
    """Non-root attach under ptrace_scope=1 must fail with a message that names the cause, leaving the target alone.
    The missing ptrace_scope/root hint and the Python traceback are reported, not judged."""
    d = next((d for ln, d in r if "non-root" in ln), {})
    tail = text.split("at07", 1)[-1]
    clear = (d.get("names_cause") or 0) > 0 or bool(
        re.search(r"PTRACE_SEIZE|Operation not permitted|permission", tail, re.I)
    )
    ev: dict = {
        "attach_rc": d.get("rc"),
        "target_rc": d.get("target_rc"),
        "error_names_cause": clear,
        "hint_ptrace_scope_or_root": (d.get("hint") or 0) > 0,
        "python_traceback": (d.get("traceback") or 0) > 0,
    }
    ok = clear and d.get("rc") not in (0, None) and d.get("target_rc") == 0
    if not clear:
        ev["reason"] = "failure gives only a status code"
    elif d.get("target_rc") != 0:
        ev["reason"] = "failed attach harmed the target"
    if not ok:
        ev["new"] = ev.get("reason") or "attach_without_permission_not_refused"
    return ("PASS" if ok else "FAIL"), ev


def at08(r, text):  # noqa: C901 - three attaches, their tools and targets
    """rocprofv3 --attach --pmc (as root) exits 0 with counter rows and its target (a normal user's) exits 0; a target
    that aborts at exit with the temporary-file errors is the known root-attach defect (as in at_02);
    rocprof-compute --attach-pid (root)
    exits 0 with counter rows for the root target, which exits 0 after printing DONE; the same for the user's target,
    where an abort (the target's console shows SIGABRT or 'terminate called' and it exits on a signal or non-zero) is
    the known root-attach defect. A target killed at its time limit is a hang (new)."""
    v3 = next((d for ln, d in r if ln.startswith("at08 pmc ")), {})
    rc = {ln.split()[1][len("compute_") :]: d for ln, d in r if ln.startswith("at08 compute_")}
    u, o = rc.get("user", {}), rc.get("root", {})
    ev: dict = {
        "rocprofv3_rc": v3.get("rc"),
        "rocprofv3_counter_rows": v3.get("counter_rows"),
        "rocprofv3_target_rc": v3.get("target_rc"),
        "rocprof_compute_rc": u.get("rc"),
        "rocprof_compute_rows": u.get("counter_rows"),
        "rocprof_compute_target_aborted": u.get("target_aborted"),
        "rocprof_compute_target_rc": u.get("target_rc"),
        "rocprof_compute_root_rc": o.get("rc"),
        "rocprof_compute_root_target_rows": o.get("counter_rows"),
        "rocprof_compute_root_target_finished": o.get("target_done"),
        "rocprof_compute_root_target_rc": o.get("target_rc"),
    }
    new: list[str] = []

    def target(who: str, d: dict) -> None:
        c = exit_status.judge_exit(
            d.get("target_rc") if isinstance(d.get("target_rc"), int) else None,
            profiled=True,
            where=who,
            hung=bool(d.get("target_hung")),
        )
        if c:
            new.append(f"{who}:{c.check}({c.detail})".replace(" ", "_"))

    if not v3:
        new.append("no_rocprofv3_attach_--pmc_line")
    else:
        if v3.get("rc") != 0 or not (v3.get("counter_rows") or 0) > 0:
            new.append(f"rocprofv3_attach_--pmc:rc{v3.get('rc')},rows{v3.get('counter_rows')}")
        checked(ev, "root_attach_user_target")
        if (
            v3.get("target_rc") not in (0, None)
            and not v3.get("target_hung")
            and v3.get("rc") == 0
            and (v3.get("counter_rows") or 0) > 0
            and (v3.get("pkl_errors") or 0) > 0
        ):
            # the root attacher's temporary files: the known root-attach defect (same signature as at_02)
            known(ev, "root_attach_user_target", f"rocprofv3_target_aborted_at_exit(target_rc={v3.get('target_rc')})")
        else:
            target("rocprofv3_target", v3)
    checked(ev, "rocprof_compute_attach_abort")
    if not u:
        new.append("no_rocprof-compute_user_target_line")
    elif u.get("target_aborted") and not u.get("target_hung") and u.get("target_rc") not in (0, None):
        known(ev, "rocprof_compute_attach_abort", f"user_target_aborted(target_rc={u.get('target_rc')})")
    else:
        if u.get("rc") != 0 or not (u.get("counter_rows") or 0) > 0:
            new.append(f"rocprof-compute_user_target:rc{u.get('rc')},rows{u.get('counter_rows')}")
        if u.get("target_aborted") or not u.get("target_done"):
            new.append(f"user_target:aborted{u.get('target_aborted')},done{u.get('target_done')}")
        target("user_target", u)
    if not o:
        new.append("no_rocprof-compute_root_target_line")
    else:
        if o.get("rc") != 0 or not (o.get("counter_rows") or 0) > 0:
            new.append(f"rocprof-compute_root_target:rc{o.get('rc')},rows{o.get('counter_rows')}")
        if not o.get("target_done") or o.get("target_aborted"):
            new.append("root_target_did_not_finish_after_rocprof-compute_attach")
        target("root_target", o)
    if new:
        ev["new"] = ",".join(new)
    return ("FAIL" if new or "known" in ev else "PASS"), ev


SIGTERM_RC = 143


def at09(r, text):
    """The target gets SIGTERM during an attached capture: the records of the capture so far must be written. The
    known defect is 0 records after an attach that succeeded and a target that ended by the SIGTERM; a missing result
    line measured nothing, any other outcome is new."""
    d = next((d for ln, d in r if "kernels_written" in d), None)
    if d is None or not isinstance(d.get("kernels_written"), int):
        return "INFRA_ERROR", {"reason": "no_at09_result_line(kernels_written_missing)"}
    n = d["kernels_written"]
    ev: dict = {"kernels_written_after_sigterm": n, "target_rc": d.get("target_rc")}
    if not d.get("attached"):
        return "INFRA_ERROR", dict(ev, reason="attach_did_not_succeed_before_the_SIGTERM")
    checked(ev, "attach_sigterm_no_records")
    if n:
        return "PASS", ev
    if d.get("target_rc") == SIGTERM_RC:
        known(ev, "attach_sigterm_no_records", "0_records_written")
    else:
        ev["new"] = f"0_records_and_target_rc{d.get('target_rc')}"
    return "FAIL", ev


# ----------------------------------------------------------------------------- partitions (current mode only)
def pg_oracle(tag: str) -> Callable:
    def f(text: str):
        mode = re.search(r"^pg mode=\S+ gpu_agents=(\d+)\s+(.*)$", text, re.M)
        r = rows(text, tag)
        if not r:
            return none_found(tag.strip())
        ev: dict = {"gpu_agents": mode.group(1) if mode else "?"}
        per = re.search(r"^pg layout physical_gpus=\d+ partitions_per_gpu=(\d+)", text, re.M)
        if tag in ("pg03", "pg02") and per and int(per.group(1)) < 2:
            return "SKIP_UNSUPPORTED", dict(ev, reason="one_partition_per_GPU(SPX):_no_sibling_partition")
        if tag.startswith("pg05"):
            _ln, d = r[-1]
            n, ok_n = d.get("processes"), d.get("complete_traces")
            if not isinstance(n, int) or not isinstance(ok_n, int) or n < 1:
                return "INFRA_ERROR", dict(ev, reason="no_processes_or_complete_traces_count_in_the_result_line")
            ev["complete"] = f"{ok_n}/{n}"
            return ("PASS" if ok_n == n else "FAIL"), (ev if ok_n == n else dict(ev, new="incomplete_traces"))
        if tag.startswith("pg06"):
            vis = [d for ln, d in r if "visible=" in ln]
            if not vis or any(not isinstance(d.get(k), int) for d in vis for k in ("kernels", "launched")):
                return "INFRA_ERROR", dict(ev, reason="no_visible_partition_line_with_kernels_and_launched")
            ok = all(d.get("rc") == 0 and d["kernels"] == d["launched"] and d["launched"] > 0 for d in vis)
            ev["cases"] = len(vis)
            return ("PASS" if ok else "FAIL"), (ev if ok else dict(ev, new="records_or_enumeration_wrong"))
        if tag.startswith("pg02"):
            return pg02(r, ev)
        if tag.startswith("pg04"):
            return pg04(r, ev)
        if tag.startswith("pg03"):
            return pg03(r, ev)
        return "PASS", dict(ev, lines=len(r), kind="measurement")

    return f


def pg03(r, ev: dict):
    """Bus-lock spill to a sibling partition and another GPU (measured): the unprofiled victims alone must exit 0 with
    their time (else INFRA_ERROR); under each profiled aggressor the victims must exit 0 with their time and the
    aggressor must still be running when it is stopped (an aggressor that exited before, or a victim that failed or
    printed no time, is a finding). The times are reported."""
    alone = next((d for ln, d in r if "victims alone" in ln), None)
    if alone is None:
        return "INFRA_ERROR", dict(ev, reason="no_pg03_victims_alone_line")
    ctl = [
        f"{w}(rc={alone.get(w + '_rc')},ms={alone.get(w) if alone.get(w) != '' else 'none'})"
        for w in ("sibling", "other_gpu")
        if alone.get(w + "_rc") != 0 or not isinstance(alone.get(w), int | float)
    ]
    if ctl:
        return "INFRA_ERROR", dict(ev, reason="unprofiled_victims_failed:" + ",".join(ctl))
    runs = [d for ln, d in r if "aggressor=" in ln]
    if not runs:
        return "INFRA_ERROR", dict(ev, reason="no_pg03_aggressor_lines")
    bad = []
    for d in runs:
        m = d.get("aggressor")
        for w in ("sibling", "other_gpu"):
            rc, ms = d.get(f"victim_{w}_rc"), d.get(f"victim_{w}")
            if rc != 0 or not isinstance(ms, int | float):
                bad.append(f"{m}:victim_{w}(rc={rc},ms={ms if ms not in ('', None) else 'none'})")
        if d.get("aggressor_rc") != "running":
            bad.append(f"{m}:aggressor_exited_before_it_was_stopped(rc={d.get('aggressor_rc')})")
    ev["lines"] = len(r)
    if bad:
        return "FAIL", dict(ev, new="pg03_run_failed:" + ",".join(bad))
    return "PASS", dict(ev, kind="measurement")


def pg02(r, ev: dict):
    """--pmc SQ_WAVES of a fixed program on partition 0 alone (solo), then on partitions 0 and 1 of one GPU at once
    (pair): every run exits 0 within its limit with counter rows, and each pair partition's median equals the solo
    median (SQ_WAVES of a fixed kernel is exact)."""
    runs = {(d.get("run"), d.get("partition")): d for ln, d in r if "run" in d}
    want = (("solo", 0), ("pair", 0), ("pair", 1))
    ev["medians"] = ",".join(f"{w}{p}:{runs[(w, p)].get('median')}" for w, p in want if (w, p) in runs) or "-"
    bad = []
    for w, p in want:
        d = runs.get((w, p))
        if d is None:
            bad.append(f"{w}{p}:no_line")
            continue
        c = exit_status.judge_exit(
            d.get("rc") if isinstance(d.get("rc"), int) else None,
            profiled=True,
            where=f"{w}{p}",
            hung=bool(d.get("hung")),
        )
        if c:
            bad.append(f"{w}{p}:{c.check}({c.detail})".replace(" ", "_"))
        elif not d.get("rows") or not isinstance(d.get("median"), int | float):
            bad.append(f"{w}{p}:no_counter_rows")
    if bad:
        return "FAIL", dict(ev, new="partition_--pmc_run_failed:" + ",".join(bad))
    solo = runs[("solo", 0)]["median"]
    diff = [f"pair{p}:{runs[('pair', p)]['median']}" for p in (0, 1) if runs[("pair", p)]["median"] != solo]
    if diff:
        return "FAIL", dict(ev, new=f"counter_values_differ_from_the_solo_run({solo}):" + ",".join(diff))
    return "PASS", ev


def pg04(r, ev: dict):
    """Start-up time and host memory with 1, 8 and all partitions visible (measured): a profiled run (kernel trace,
    PC sampling) that does not exit 0 within its limit is a finding; an unprofiled one (bare) means nothing can be
    compared (INFRA_ERROR)."""
    runs = [d for ln, d in r if "mode" in d]
    if not runs:
        return "INFRA_ERROR", dict(ev, reason="no_pg04_run_lines")
    bad, ctl = [], []
    for d in runs:
        c = exit_status.judge_exit(
            d.get("rc") if isinstance(d.get("rc"), int) else None,
            profiled=d.get("mode") != "bare",
            where=f"visible{d.get('visible')}_{d.get('mode')}",
            hung=bool(d.get("hung")),
        )
        if c:
            (ctl if not c.profiled else bad).append(f"{c.where}:{c.check}({c.detail})".replace(" ", "_"))
    if ctl:
        return "INFRA_ERROR", dict(ev, reason="unprofiled_run_failed:" + ",".join(ctl))
    if bad:
        return "FAIL", dict(ev, new="profiled_run_failed:" + ",".join(bad))
    for d in runs:
        ev[f"maxrss_mb_{d.get('visible')}_{d.get('mode')}"] = d.get("maxrss_mb")
        ev[f"first_step_s_{d.get('visible')}_{d.get('mode')}"] = d.get("first_step_s")
    return "PASS", dict(ev, lines=len(runs), kind="measurement")


def interfaces_oracle(text: str):
    """'== <mode> rc=.. launch_sync_ns=..' per mode, then its interface lines (measurement)."""
    modes = {m: (int(rc), ns) for m, rc, ns in re.findall(r"^== (\S+) rc=(-?\d+) .*?launch_sync_ns=(\S+)", text, re.M)}
    if not modes:
        return none_found("interfaces")
    ev: dict = {f"launch_sync_ns_{m}": ns for m, (rc, ns) in modes.items()}
    unsupported = re.findall(r"^== (\S+) skipped=unsupported\(", text, re.M)  # modes this GPU cannot run
    if unsupported:
        ev["unsupported_modes"] = ",".join(unsupported)
    if modes.get("bare", (1, "NA"))[0] != 0 or modes["bare"][1] == "NA":
        return "INFRA_ERROR", dict(ev, reason="benchmark_failed_without_a_profiler")
    failed = [f"{m}:rc{rc}" for m, (rc, ns) in modes.items() if rc != 0 or ns == "NA"]
    if failed:
        return "FAIL", dict(ev, failed=",".join(failed), new=",".join(failed))
    return "PASS", dict(ev, kind="measurement")


def evwait_threads_oracle(text: str):
    """Per-thread CPU per mode (measured). Every mode's run must exit 0 within its limit ('== <mode> end rc= hung='):
    a profiled run that fails, hangs or was gone before it could be measured (target_not_found) is a finding; the same
    for the unprofiled run (bare) means nothing can be compared (INFRA_ERROR)."""
    m = re.findall(r"^\s+\S+\s+\S+\s+[\d.]+%", text, re.M)
    ev: dict = {"thread_lines": len(m)}
    bad, ctl = [], []
    for mode, how, rest in re.findall(r"^== (\S+) (end|target_not_found)\b(.*)$", text, re.M):
        d = kv(rest)
        c = exit_status.judge_exit(
            d.get("rc") if isinstance(d.get("rc"), int) else None,
            profiled=mode != "bare",
            where=mode,
            hung=bool(d.get("hung")),
        )
        why = f"{c.check}({c.detail})".replace(" ", "_") if c else ("gone_after_3s" if how != "end" else "")
        if why:
            (bad if mode != "bare" else ctl).append(f"{mode}:{why}")
    if ctl:
        return "INFRA_ERROR", dict(ev, reason="unprofiled_benchmark_failed:" + ",".join(ctl))
    if bad:
        return "FAIL", dict(ev, new="profiled_benchmark_failed:" + ",".join(bad))
    if not re.search(r"^== \S+ end\b", text, re.M):
        return "INFRA_ERROR", dict(ev, reason="no_mode_end_lines(exit_status_not_recorded)")
    return ("PASS" if m else "INFRA_ERROR"), dict(ev, kind="measurement")


# ----------------------------------------------------------------------------- device counting on RDNA
def rdna_precondition(text: str) -> tuple[bool, dict]:
    """RDNA (gfx11/gfx12 below gfx1250) without KFD profiler interface v2: device counting needs the GPU performance
    level profile_standard (documented: rocprofv3 how-to "Setting GPU performance level for PMC profiling"); the SDK
    prints a warning naming the fix, quoted from the run's consoles ('perf_level_warning' line). (unmet, evidence):
    unmet when the precondition applies and the recorded level is another one."""
    gfx = re.search(r"^lab_gfx=(\S*)", text, re.M)
    if not (gfx and gfx.group(1).startswith("gfx1")):
        return False, {}
    pl = next((kv(ln) for ln in text.splitlines() if ln.startswith("perf_level gpu=")), {})
    lvl, applies = pl.get("level", "unknown"), pl.get("perf_level_needed")
    ev: dict = {"perf_level": lvl, "kfd_profiler": pl.get("kfd_profiler", "NA"), "precondition_applies": applies}
    doc = next((kv(ln) for ln in text.splitlines() if ln.startswith("doctor rc=")), None)
    if doc:
        ev["doctor_perf_level_lines"] = doc.get("perf_level_lines", "NA")
    w = re.search(r"^perf_level_warning src=(\S+) text=\[([^\]]*)\]", text, re.M)
    if w:
        ev["sdk_perf_level_warning"] = (w.group(1) + ":" + w.group(2)[:200]) if w.group(2) else "not_printed"
    return applies == 1 and lvl not in ("unknown", "profile_standard"), ev


def precondition_reason(pev: dict) -> str:
    return (
        f"precondition_not_met:GPU_perf_level_{pev.get('perf_level')}_not_profile_standard(documented,_"
        "rocprofv3_how-to_Setting_GPU_performance_level_for_PMC_profiling)"
    )


def precondition_verdict(ev: dict, pev: dict):
    """Unmet perf-level precondition: UNSUPPORTED while the SDK warning was printed; FAIL when the run's consoles carry
    no such warning (the documented warning is the only thing that tells the user)."""
    if pev.get("sdk_perf_level_warning") == "not_printed":
        return "FAIL", dict(ev, **pev, reason=precondition_reason(pev), new="documented_perf_level_warning_missing")
    return "SKIP_UNSUPPORTED", dict(ev, **pev, reason=precondition_reason(pev))


def no_counting_privilege(text: str, total, expected) -> dict:
    """Evidence of a device-counting session that ran without CAP_PERFMON and CAP_SYS_ADMIN and counted less than 5%
    of the waves launched ({} otherwise): KFD refuses its device lock, so it cannot count other processes' waves (a
    container started without those capabilities). With either capability, or capabilities unknown, a low total stays
    judged."""
    caps = next((kv(ln) for ln in text.splitlines() if ln.startswith("session_caps ")), {})
    if "perfmon" not in caps or caps.get("perfmon") or caps.get("sys_admin"):
        return {}
    if total is None or not expected or total >= 0.05 * expected:
        return {}
    w = re.search(r"^perm_warning src=(\S+) text=\[([^\]]*)\]", text, re.M)
    return {
        "session_caps": "perfmon=0,sys_admin=0",
        "reason": f"device-wide counting cannot see other processes' waves here (session total {int(total)} of "
        f"{int(expected)} waves launched): the counting session runs without CAP_PERFMON and CAP_SYS_ADMIN, so KFD "
        "refuses its device lock" + (f"; SDK warning in {w.group(1)}: {w.group(2)[:200]}" if w else ""),
    }


def rdna_zero(total, expected, pev: dict) -> dict:
    """A device-counting total below 5% of the waves launched on RDNA where the precondition is met or does not
    apply."""
    if not pev or total is None or not expected or total >= 0.05 * expected:
        return {}
    if pev.get("perf_level") == "profile_standard":
        return {"new": "device_counting_reads_0_at_profile_standard"}
    pl, pa = pev.get("perf_level"), pev.get("precondition_applies")
    return {"new": f"device_counting_reads_0(perf_level={pl},precondition_applies={pa})"}


def dc_plain(text: str):
    """'dc plain' lines: a root device-counter daemon next to an unprofiled user process."""
    r = [ln for ln in text.splitlines() if ln.startswith("dc plain ")]
    if not r:
        return none_found("dc_plain")
    ctl = [f"{_dc_tag(ln)}:user_rc{kv(ln).get('user_rc')}" for ln in r if kv(ln).get("user_rc") != 0]
    if ctl:
        return "INFRA_ERROR", {"reason": "unprofiled_user_failed:" + ",".join(ctl)}
    dead = [f"{_dc_tag(ln)}:daemon_rc{kv(ln).get('daemon_rc')}" for ln in r if kv(ln).get("daemon_rc") != 0]
    if dead:
        return "FAIL", {"new": "device-counting_session_failed:" + ",".join(dead)}
    tot = med([_daemon_total(ln) for ln in r])
    exp = med([kv(ln).get("expected_user_waves") for ln in r])
    if tot is None or not exp:
        return "INFRA_ERROR", {"reason": "device-counter_daemon_gave_no_total", "user_waves_launched": exp}
    err = 100 * abs(tot - exp) / exp if tot else None
    ev = {"daemon_total": tot, "user_waves_launched": exp, "error_pct": round(err, 2) if err is not None else None}
    unmet, pev = rdna_precondition(text)
    if unmet:
        return precondition_verdict(ev, pev)
    blind = no_counting_privilege(text, tot, exp)
    if blind:
        return "SKIP_UNSUPPORTED", dict(ev, **blind)
    ok = err is not None and err < 2
    ev = dict(ev, **pev, **rdna_zero(tot, exp, pev))
    if not ok and "new" not in ev:
        ev["new"] = "daemon_total_not_the_waves_launched"
    return ("PASS" if ok else "FAIL"), ev


def h8_oracle(text: str):
    if "STOP: possible hang" in text:
        return "FAIL", {"reason": "possible_hang(see_dmesg_errors.txt)", "new": "possible_hang"}
    end = re.search(r"\bend: (hang=.*)$", text, re.M)
    health = re.search(r"\bhealth rc=(-?\d+)", text)
    if not end or not health:
        return "INFRA_ERROR", {"reason": "no_end_or_health_line"}
    d = kv(end.group(1))
    ev: dict = {k: d.get(k) for k in ("a_rc", "a_steps", "a_samples", "b_runs", "b_fail")} | {
        "health_rc": int(health.group(1))
    }
    if not d.get("b_runs") or not d.get("a_steps"):
        return "INFRA_ERROR", dict(ev, reason="sampler_or_counter_process_did_not_run")
    bad = [
        k
        for k, ok in (
            ("a_rc", d.get("a_rc") == 0),
            ("a_samples", (d.get("a_samples") or 0) > 0),
            ("b_fail", d.get("b_fail") == 0),
            ("health_rc", ev["health_rc"] == 0),
        )
        if not ok
    ]
    ev["failed"] = ",".join(bad) or "-"
    if bad:
        ev["new"] = ev["failed"]
    return ("FAIL" if bad else "PASS"), ev

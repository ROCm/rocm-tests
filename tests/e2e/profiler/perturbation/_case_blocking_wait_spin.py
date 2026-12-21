# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Blocking waits under the profiler.

event_wait_bench sets hipDeviceScheduleBlockingSync and waits on 20 kernels of 50 ms each; it reports the CPU used by
the whole process and by the waiting thread during the waits. Once the profiler's signal pool has taken every KFD
event, waits spin instead of sleeping. Oracle: the waiting thread's CPU during the waits under --kernel-trace and
--sys-trace is at most 25 percentage points above the unprofiled run. The rest of the process is reported apart: under
--kernel-trace rocprofiler-sdk's completion monitor polls a core while kernels are in flight (by design per its
source), reported, not judged. Without the per-thread figure the process CPU is judged instead; a profiled run that
lacks the per-thread figure the unprofiled run printed is a new finding (not the spin). Every run must exit 0: a
profiled run that fails is a finding, an unprofiled one that fails is INFRA_ERROR.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import checked, drive, fnum, no_result, run_exits, with_exit_findings


def judge(res: dict) -> Verdict:
    exits, infra = run_exits(
        {"rc": r["rc"], "profiled": m != "none", "where": m, "text": r.get("tail", "")}
        for m in ("none", "kernel", "sys")
        if "rc" in (r := res.get(m) or {})
    )
    if infra:
        return infra
    return with_exit_findings(_judge(res), exits)


def _judge(res: dict) -> Verdict:
    c = {m: fnum((res.get(m) or {}).get("cpu")) for m in ("none", "kernel", "sys")}
    t = {m: fnum((res.get(m) or {}).get("thread")) for m in ("none", "kernel", "sys")}
    if c["none"] is None:
        return Verdict(INFRA_ERROR, reason="no EVWAIT line from the unprofiled run")
    ev = {f"cpu_pct_{m}": c[m] for m in c}
    per_thread = t["none"] is not None
    if per_thread:
        ev.update({f"wait_thread_cpu_pct_{m}": t[m] for m in t})
    bad, noresult, nothread, monitor = [], [], [], []
    for m in ("kernel", "sys"):
        if c[m] is None:
            noresult.append(m)
            continue
        if per_thread:
            if t[m] is None:
                nothread.append(m)
                continue
            if not t[m] <= t["none"] + 25:
                bad.append(m)
            if (c[m] - (t[m] or 0)) - (c["none"] - t["none"]) > 50:
                monitor.append(m)
        elif not c[m] <= c["none"] + 25:
            bad.append(m)
    reported = [
        f"another thread polls a core under {','.join(monitor)} (rocprofiler-sdk's completion monitor polls rather "
        "than sleeps; by design per its source, not judged)"
    ] * bool(monitor)
    if noresult or nothread:
        return Verdict.from_findings(
            [Finding(m, "no_EVWAIT_line", f"no EVWAIT line under {m} (see its log)") for m in noresult]
            + [
                Finding(m, "no_wait_thread_figure", f"EVWAIT line under {m} lacks wait_thread_cpu_pct")
                for m in nothread
            ]
            + [Finding(m, "waits_spin", f"wait CPU {c[m]}%") for m in bad],
            reported=reported,
            evidence=ev,
        )
    if not bad:
        return Verdict(PASS, reported=reported, evidence=ev)
    over = [m for m in bad if c[m] > 100]
    ev["cpu_over_one_core_under"] = ",".join(over)
    k = t if per_thread else c
    return Verdict.from_findings(
        [Finding(m, "waits_spin", f"wait CPU {k[m]}% vs {k['none']}% unprofiled", "blocking_wait_spin") for m in bad],
        reported=reported,
        evidence=ev,
    )


def run(ctx: CaseContext) -> Verdict:
    res, tail = drive(ctx, "blocking_wait_spin.py", {"bin": ctx.binaries["event_wait_bench"]}, timeout=900)
    if res is None:
        return no_result("blocking_wait_spin.py", tail)
    return checked(judge(res), "blocking_wait_spin")

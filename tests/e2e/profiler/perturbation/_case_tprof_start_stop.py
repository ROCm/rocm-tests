# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.profiler started and stopped 20 times in a running training loop.

Each process: 20 baseline steps after warm-up, then 20 cycles of 5 steps before the start, 3 profiled steps (the
profiler's start inside the first one's time, its stop inside the last one's), 3 recovery steps and 5 measured steps;
every step's time is printed. Four process kinds alternate, ROCM_TEST_PROFILER_REPEATS (default 5) of each: prof
(windows' results read only after the loop: the profiler's own effect), ctrl (the same steps without the profiler),
prof_read (results read right after each stop, as many scripts do), ctrl_burst (no profiler; a pure-Python burst as long
as prof_read's stop+read time where the window ends). Short launch-bound steps sit at one of two speed levels per
process, so every process's steps are first normalised by its own level: each cycle's steps divided by the median of
that process's 5 steps before the cycle's window (the baseline steps by their own median). The profiled processes are
then compared with the control processes' same normalised steps (per-step median): a difference in differences that
removes each process's level and keeps the effects the controls share (Python bursts, drift). Oracle (prof against ctrl,
the area's window rules, ``_rounds``): no hang; every window records GPU events; recovery after each stop (median over
the cycles of the steps until the rolling median of 5 normalised steps is within 1% of the control processes' same
steps) within 3 steps, INCONCLUSIVE whenever the control processes already fail the rule against each other (median over
the cycles); the start/stop stall (median over the cycles of the slower of the first and last profiled step, minus the
control median step, in ms) at most one control median step; the normalised measured steps of every cycle within 1% of
the control processes' (Student-t interval on the paired per-repeat ratios: PASS when the upper end is within, FAIL when
the lower end is above, else INCONCLUSIVE). The stall rule allows one step: torch.profiler's start plus stop takes about
6 ms against this workload's 2 ms step, so 49 fails on any build where they take more than one step. prof_read vs ctrl
and ctrl_burst vs ctrl are reported only: any burst of Python work between steps slows the next steps for a while
without any profiler.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler import _rounds as rounds
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import checked, drive, fnum, kv, median, no_result, torch_precondition

KINDS = ("prof", "ctrl", "prof_read", "ctrl_burst")
BASE_STEPS, CYCLES, CYCLE = 20, 20, 16  # steps_ms layout: 20 baseline steps, then 16 per cycle
START, STOP, AFTER = 5, 7, 8  # in a cycle: first and last profiled step, first recovery step
MEASURED = [BASE_STEPS + c * CYCLE + i for c in range(CYCLES) for i in range(11, 16)]


def pct(p: float, c: float) -> float:
    return round(100 * (p / c - 1), 1)


def normalise(steps: list[float]) -> list[float]:
    """One process's steps divided by its own level: the baseline steps by their median, each cycle's 16 steps by the
    median of that cycle's 5 steps before the window (each process runs at its own speed level)."""
    out: list[float] = []
    lv = median(steps[:BASE_STEPS]) or 0.0
    out += [x / lv if lv else 0.0 for x in steps[:BASE_STEPS]]
    for c in range(CYCLES):
        s0 = BASE_STEPS + c * CYCLE
        cyc = steps[s0 : s0 + CYCLE]
        lv = median(cyc[:START]) or 0.0
        out += [x / lv if lv else 0.0 for x in cyc]
    return out


def cycle_rules(prof: list[list[float]], ctrl: list[list[float]]) -> dict:
    """Recovery (on the normalised steps) and stall (in ms) of every cycle (``_rounds.recovery`` / ``stall``) and their
    medians over the cycles; recovery is INCONCLUSIVE whenever the controls fail the rule against each other."""
    big = 10**6
    recs, selfs, stalls = [], [], []
    np_, nc = [normalise(x) for x in prof], [normalise(x) for x in ctrl]
    for c in range(CYCLES):
        s0 = BASE_STEPS + c * CYCLE
        end = s0 + CYCLE
        r = rounds.recovery([x[:end] for x in np_], [x[:end] for x in nc], s0 + AFTER)
        if r["state"] == "invalid":
            continue
        recs.append(median([big if v is None else v for v in r["steps"]]))
        selfs.append(median([big if v is None else v for v in r["self_steps"]]))
        st = rounds.stall([x[:end] for x in prof], [x[:end] for x in ctrl], s0 + START, s0 + STOP)
        if st["stall_ms"] is not None:
            stalls.append((st["stall_ms"], st["base_step_ms"]))
    rec, slf = median(recs), median(selfs)
    stall_ms = median([x for x, _ in stalls])
    base_ms = median([y for _, y in stalls])
    if rec is None or stall_ms is None:
        return {"recovery": {"state": "invalid", "text": "no cycle with data"}, "stall": {"state": "invalid"}}
    if slf is not None and slf > rounds.RECOVERY_STEPS:
        rstate = "band"
    else:
        rstate = "ok" if rec <= rounds.RECOVERY_STEPS else "over"
    return {
        "recovery": {
            "state": rstate,
            "steps": rec,
            "self_steps": slf,
            "text": f"median over cycles {rec} steps (control against control {slf}; limit {rounds.RECOVERY_STEPS})",
        },
        "stall": {
            "state": "ok" if stall_ms <= (base_ms or 0) else "over",
            "stall_ms": stall_ms,
            "text": f"median over cycles {stall_ms} ms over the control median step {base_ms} ms",
        },
    }


def judge(res: dict, clock_gap_s: float = 0.0) -> Verdict:
    end = {k: [] for k in KINDS}
    jobs: list[dict] = []
    stop, empty = [], 0
    for r in res.get("runs", []):
        k, line = r["kind"], r.get("line") or ""
        if r.get("hung"):
            return Verdict.from_findings([Finding(k, "hang", f"run {r['run']} mode {k}: no output for 300 s")])
        if not line:
            if k in ("prof", "prof_read"):
                return Verdict.from_findings([Finding(k, "no_result", f"run {r['run']} mode {k} rc {r.get('rc')}")])
            return Verdict(
                INFRA_ERROR, reason=f"run {r['run']} mode {k}: control run gave no result (rc {r.get('rc')})"
            )
        f = kv(line)
        end[k].append(fnum(f.get("end_ms")))
        jobs.append({"mode": k, "round": r["run"], "steps": f.get("steps_ms", "")})
        if k == "prof":
            empty += int(f.get("empty_windows", 0))
        elif k == "prof_read":
            stop.append(fnum(f.get("stop_ms")))
            empty += int(f.get("empty_windows", 0))
    pe, ce, re_, be = (median(end[k]) for k in KINDS)
    if None in (pe, ce):
        return Verdict(INFRA_ERROR, reason="no complete set of runs")
    ev = {
        "profiled_end_ms": pe,
        "control_end_ms": ce,
        "lasting_pct": pct(pe, ce),
        "empty_windows": empty,
        "read_after_stop_pct": pct(re_, ce) if re_ else None,
        "python_burst_pct": pct(be, ce) if be else None,
        "stop_and_read_ms": median(stop),
    }
    if empty:
        known = "kineto_clock_gap" if clock_gap_s > 1.0 else None
        return Verdict.from_findings(
            [Finding("tprof", "windows_without_gpu_events", f"{empty} windows without GPU events", known)], evidence=ev
        )
    prof = [rounds.steps_of(j["steps"]) for j in jobs if j["mode"] == "prof"]
    ctrl = [rounds.steps_of(j["steps"]) for j in jobs if j["mode"] == "ctrl"]
    comps = cycle_rules(prof, ctrl)
    norm = [dict(j, steps=normalise(rounds.steps_of(j["steps"]))) for j in jobs if j["mode"] in ("prof", "ctrl")]
    comps["measured_steps_after_recovery"] = rounds.evaluate(
        norm, "ctrl", "prof", "", rounds.OUTSIDE_LIMIT, steps_key="steps", part=MEASURED
    )
    ev.update(
        recovery_steps=comps["recovery"].get("steps"),
        recovery_self_steps=comps["recovery"].get("self_steps"),
        stall_ms=comps["stall"].get("stall_ms"),
    )
    return rounds.conclude([], comps, evidence_=ev)


def run(ctx: CaseContext) -> Verdict:
    v = torch_precondition(ctx)
    if v:
        return v
    n = repeats(5)
    res, tail = drive(
        ctx, "tprof_start_stop.py", {"python": ctx.torch_python, "repeats": n}, timeout=max(2400, 480 * n)
    )
    if res is None:
        return no_result("tprof_start_stop.py", tail)
    gap = float(ctx.facts().get("clock_gap_s") or 0.0)
    return checked(judge(res, gap), clock_gap_s=gap)

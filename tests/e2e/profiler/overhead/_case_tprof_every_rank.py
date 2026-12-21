# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.profiler on every rank of a DDP job (drivers/ddp_bench.py under torchrun, every GPU up to 8).

The area's rounds (``_rounds.run_rounds``): one discarded unprofiled warm-up job, then at least 3 rounds of two jobs of
40 steps in a seeded random order per round (up to 5 while an interval straddles its limit), each limited to 1,800 s: no
profiler, and a torch.profiler window (CPU and GPU activity) over steps 10-14 on every rank, its start and stop inside
the times of steps 10 and 14. Every job prints the slowest rank's time of every step. Intervals are Student-t intervals
on the paired per-round ratios (``_rounds``). Oracle: every rank records GPU events in every profiled job (the job's
minimum over ranks above 0); the area's window rules (``_rounds``): before the window (steps 0-9) and from 3 steps after
it (18-39) within 1% of the unprofiled jobs' same steps, inside the window (steps 10-14) within 15% (torch.profiler
window limit), recovery (rolling median of 5 steps within 1% of the unprofiled per-step median, from step 15) within 3
steps, and the start/stop stall (the slower of steps 10 and 14 minus the unprofiled median step) at most one median
step; PASS when every interval's upper end is within its limit, FAIL when a lower end is above it, else INCONCLUSIVE.
The window's results (GPU events per rank) are read after the training loop, not right after the stop: that read is a
CPU burst that slows the next steps without any profiler. Known defects, each on its own rule only: the stall over one
step and the recovery over 3 steps are the torch.profiler stop stall (``tprof_stop_stall``: the stop call's CPU time
slows the next steps), the window over 15% its GPU-activity cost (``tprof_gpu_activity_cost``); the before and after
rules keep their own verdicts. The window's cost per GPU
event and the start-up and finalization of each mode are reported. On a host that was suspended since boot, a rank
without GPU events is the known clock-domain defect (FAIL known). Needs at least 2 GPUs.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler import _rounds as rounds
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    clock_gap_checked,
    drivers,
    field,
    first_line,
    gpu_count_check,
    med,
    nums,
    phase_report,
    phases,
    ranks,
    round2,
    torch_check,
    torchrun,
)

KNOWN_KEYS = ("kineto_clock_gap", "tprof_stop_stall", "tprof_gpu_activity_cost")
GAP_MIN_S = 1.0
WIN = (10, 15)  # torch.profiler window: steps 10-14


def judge(n: int, jobs: list[dict], gap: float) -> Verdict:
    """jobs: {"mode" none|tprof, "round", "rc", "line", "steps", "startup_s", "finalize_s"} (warm-up excluded)."""
    none = [j for j in jobs if j["mode"] == "none" and j["rc"] == 0 and rounds.steps_of(j["steps"])]
    if len(none) < rounds.MIN_ROUNDS:
        return Verdict(INFRA_ERROR, reason=f"the unprofiled DDP jobs gave {len(none)} results")
    prof = [j for j in jobs if j["mode"] == "tprof"]
    ev: dict = {"ranks": n, "step_ms": med(field(j["line"], "step_median_ms_max_rank") for j in none)}
    pev, reported = phase_report(jobs, ("none", "tprof"))
    ev.update(pev)
    bad: list[Finding] = []
    for j in prof:
        if j["rc"] != 0 or not rounds.steps_of(j["steps"]):
            bad.append(Finding(f"tprof_{j['round']}", "run_failed", f"rc={j['rc']}"))
            continue
        e = nums([field(j["line"], "tprof_gpu_events_min")])
        if not e or e[0] <= 0:
            if gap > GAP_MIN_S:
                why = f"a rank recorded no GPU events on a host suspended {gap:.1f} s since boot"
                bad.append(Finding(f"tprof_{j['round']}", "gpu_events", why, "kineto_clock_gap"))
            else:
                bad.append(Finding(f"tprof_{j['round']}", "rank_without_gpu_events", f"minimum over ranks {e}"))
    good = [j for j in prof if j["rc"] == 0 and rounds.steps_of(j["steps"])]
    if bad or not good:
        return rounds.conclude(bad or [Finding("tprof", "results_missing", "no profiled job")], {}, evidence_=ev)
    comps = rounds.window_rules(jobs, "tprof", rounds.TPROF_WINDOW_LIMIT, WIN, name="window")
    comps["window_stall"]["known"] = "tprof_stop_stall"
    comps["window_recovery"]["known"] = "tprof_stop_stall"
    comps["window"]["known"] = "tprof_gpu_activity_cost"
    ev.update(recovery_steps=comps["window_recovery"]["steps"], stall_ms=comps["window_stall"]["stall_ms"])
    events = min(nums(field(j["line"], "tprof_gpu_events_min") for j in good) or [0])
    ev["min_rank_gpu_events"] = events
    w = comps["window"]
    us = None
    if w["base"] and w["prof"] and events:
        us = round2(1e3 * (w["prof"] - w["base"]) * (WIN[1] - WIN[0]) / events)
    ev["window_added_us_per_gpu_event"] = us
    reported.append(f"torch.profiler window (steps 10-14): {w['text']}, {us} us added per GPU event")
    v = rounds.conclude([], comps, evidence_=ev, reported=reported)
    return v.mark_checked("tprof_stop_stall", "tprof_gpu_activity_cost") if v.status in ("PASS", "FAIL") else v


def run(ctx: CaseContext) -> Verdict:
    bad = torch_check(ctx)
    if bad:
        return bad
    n = ranks(ctx)
    bad = gpu_count_check(ctx, n, 2)
    if bad:
        return bad
    gap = float(ctx.facts().get("clock_gap_s") or 0.0)

    def one(m: str, r: int) -> dict:
        extra = ["--tprof"] if m == "tprof" else []
        cmd = torchrun(ctx, n, [], [drivers(ctx, "ddp_bench.py"), "--steps", "40", *extra], (29500, 2000))
        rr = ctx.run(cmd, cwd=ctx.work, timeout=1800, label=f"{m}_{r}")
        line = first_line(rr.output, "DDP")
        ctx.log(f"{m} round {r}: rc={rr.rc} {line[:400]}")
        return {
            "mode": m,
            "round": r,
            "rc": rr.rc,
            "line": line,
            "steps": field(line, "steps_ms"),
            **phases(line, rr.duration),
        }

    _, v = rounds.run_rounds(
        ctx.log, ("none", "tprof"), one, lambda js: judge(n, js, gap), warmup=("none",), tag="tprof"
    )
    return clock_gap_checked(v, gap)

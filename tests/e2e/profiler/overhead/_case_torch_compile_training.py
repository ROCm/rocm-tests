# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.compile (Inductor, Triton kernels) training of a small transformer under the profiler.

drivers/trn_compile.py times every step after compilation (10 warm-up steps, 40 timed) and stamps the timed span. The
area's rounds (``_rounds.run_rounds``): one discarded unprofiled warm-up run (it also fills the shared Inductor cache,
so every measured run loads the same compiled kernels), then at least 3 rounds of no profiler, rocprofv3 --kernel-trace
and rocprofv3 --sys-trace (CSV, per-process output ``-d .../%pid%``: Inductor's compile workers run under the profiler
too and must not overwrite the trainer's files) in a seeded random order per round, up to 5 while an interval straddles
its limit. Every run has the same Inductor cache directory and a 1,200 s limit. A run's value is the median of its 40
steps; intervals are Student-t intervals on the paired per-round ratios (``_rounds``). Trace records are counted inside
the timed steps only (the driver's CLOCK_BOOTTIME span); the trainer is the process with the most of them. Oracle: every
profiled run has kernel records inside the timed steps and no run of a mode holds fewer than 98% of the mode's median
run; a profiled run without step times fails; fewer than 3 unprofiled runs with step times is INFRA_ERROR. The step is
launch-bound (a few ms), so time is judged against the profiler cost per kernel dispatch and per traced API call
measured in the same session under each mode's options (``_util.reference``, the area's ``_reference_cost``;
rocprofiler-sdk publishes no per-dispatch figure): a mode FAILs when the lower end of its added step time's interval is
above twice kernels per timed step x the dispatch cost + API records per timed step x the call cost, PASSes when the
upper end is within it, else INCONCLUSIVE; the tier limits (kernel trace 5%, system trace 15%) are reported with their
intervals, start-up and finalization apart from the steady state. A reference loop that fails without a profiler is
INFRA_ERROR, under it a failure.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler import _rounds as rounds
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    drivers,
    field,
    first_line,
    kernel_loss,
    med,
    nums,
    phase_report,
    phases,
    reference,
    round2,
    torch_check,
    window_records,
)

LIMITS = {"kernel": 5.0, "sys": 15.0}
STEPS = 40  # trn_compile.py: 10 warm-up and 40 timed steps


def judge(jobs: list[dict], refs: dict | None = None) -> Verdict:
    """jobs: {"mode", "round", "rc", "step", "steps", "kernels", "api" (the trainer's records in the timed steps),
    "startup_s", "finalize_s"}; refs: the measured reference of each profiled mode (``_reference_cost.Reference``)."""
    base = nums(j["step"] for j in jobs if j["mode"] == "none" and j["rc"] == 0)
    if len(base) < rounds.MIN_ROUNDS:
        return Verdict(INFRA_ERROR, reason=f"the unprofiled runs gave {len(base)} step times")
    refs = refs or {}
    for m, ref in refs.items():
        if not ref.known and not ref.profiled_failed and not ref.unmeasurable:
            return Verdict(INFRA_ERROR, reason=f"the {m} reference loop: {ref.problem}")
    ev: dict = {"step_ms": med(base), "rounds": max(j["round"] for j in jobs)}
    pev, reported = phase_report(jobs, ("none", *LIMITS))
    ev.update(pev)
    bad: list[Finding] = []
    comps: dict[str, dict] = {}
    not_judged: list[str] = []
    for m, lim in LIMITS.items():
        mj = [j for j in jobs if j["mode"] == m]
        ks = [j.get("kernels") for j in mj]
        ev[f"{m}_kernel_records"] = ks
        for p in kernel_loss({f"run{j['round']}": j.get("kernels") for j in mj}):
            bad.append(
                Finding(m, "profiled_run_without_kernel_records" if "no_kernel" in p else "kernel_records_lost", p)
            )
        if any(j["rc"] != 0 or not nums([j["step"]]) for j in mj) or not mj:
            bad.append(Finding(m, "profiled_runs_gave_no_step_time", str([(j["round"], j["rc"]) for j in mj])))
            continue
        ref = refs.get(m)
        if ref is not None and ref.unmeasurable:
            not_judged.append(f"{m}_dispatch_cost ({ref.problem})")
            continue
        if ref is None or not ref.known:
            bad.append(Finding(m, "reference_loop_failed_under_the_profiler", ref.problem if ref else "not measured"))
            continue
        kps = (med([k for k in ks if k]) or 0) / STEPS
        aps = (med([j.get("api") for j in mj if j.get("api") is not None]) or 0) / STEPS
        ref_us = ref.cost_us(kps, aps)
        if not kps or ref_us is None:
            bad.append(Finding(m, "dispatch_cost_unknown", f"kernels per step {kps}"))
            continue
        tier = rounds.evaluate(jobs, "none", m, "step", lim, steps_key="steps")
        added = rounds.added_cost(jobs, "none", m, "step", round(2e-3 * ref_us, 4), steps_key="steps")
        comps[f"{m}_dispatch_cost"] = added
        us = round2(1e3 * added["point"] / kps) if added["point"] is not None else None
        ev.update(rounds.evidence(f"{m}_trace", tier))
        ev.update({f"{m}_added_us_per_dispatch": us, f"{m}_reference_us_per_dispatch": round2(ref_us / kps)})
        ev[f"{m}_reference"] = ref.text()
        reported.append(
            f"{m}: {tier['text']} against the {lim}% tier limit (reported); {us} us added per dispatch against the "
            f"measured reference of {round2(ref_us / kps)} us"
        )
    return rounds.conclude(
        bad, comps, evidence_=ev, metrics={"step_ms": float(med(base) or 0.0)}, reported=reported, not_judged=not_judged
    )


def run(ctx: CaseContext) -> Verdict:
    bad = torch_check(ctx)
    if bad:
        return bad
    script = drivers(ctx, "trn_compile.py")
    env = {"TORCHINDUCTOR_CACHE_DIR": ctx.path("inductor")}
    refs = {m: reference(ctx, [f"--{m}-trace", "-f", "csv"], label=f"ref_{m}", python=ctx.torch_python) for m in LIMITS}

    def one(m: str, r: int) -> dict:
        out = ctx.path(f"t_{m}_{r}")
        pre = (
            [] if m == "none" else [ctx.rocprofv3, f"--{m}-trace", "-f", "csv", "-d", f"{out}/%pid%", "-o", "run", "--"]
        )
        rr = ctx.run([*pre, ctx.torch_python, script], cwd=ctx.work, timeout=1200, env=env, label=f"{m}_{r}")
        line = first_line(rr.output, "TRN ")
        win = window_records(ctx, out, line) if m != "none" else {}
        main = max(win.values(), key=lambda c: c.get("kernel", 0), default={})
        k, a = (main.get("kernel", 0), main.get("api", 0)) if m != "none" else (None, None)
        ctx.rm(out)
        ctx.log(f"mode={m} run={r} rc={rr.rc} step_ms={field(line, 'median_ms')} kernel_records={k} api_records={a}")
        return {
            "mode": m,
            "round": r,
            "rc": rr.rc,
            "step": field(line, "median_ms"),
            "steps": field(line, "steps_ms"),
            "kernels": k,
            "api": a,
            **phases(line, rr.duration),
        }

    _, v = rounds.run_rounds(ctx.log, ("none", *LIMITS), one, lambda js: judge(js, refs), warmup=("none",), tag="trn")
    return v

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Concurrent collectives on several streams (heavy, 4 to 8 GPUs).

DDP training on every GPU of the node (at least 4, up to 8) with 3 extra all-reduces (64 MB) on separate streams per
step, without a profiler, under --kernel-trace --rccl-trace and under --sys-trace (per-rank output), three rounds with
the mode order rotated. Oracle: no hang or failure, every profiled run writes kernel records; the slowest rank's median
step time (median over the rounds) is judged against the per-event cost of the same profiler options, not a fixed
percentage. rocprofiler-sdk publishes no per-event figure, so the reference is measured in the same session (the area's
``_reference_cost``: a launch-bound PyTorch dispatch loop and a HIP-call loop on one GPU, without a profiler and under
each mode's options, their kernel and HIP/HSA/RCCL API records counted) as a cost per kernel dispatch and per traced API
call. The step increase must stay within REF_FACTOR (2) times kernels per step x the dispatch cost plus API records per
step x the call cost, after subtracting the spread of the unprofiled rounds; over it only inside that spread is
INCONCLUSIVE. Records counted: kernel and HIP/HSA/RCCL API records of every rank that start inside the timed steps
(ddp_bench's measure_boot_ns span on the trace clock), divided by ranks and timed steps; process start-up, model build,
RCCL/DDP init and the warm-up steps are left out (the most frequent API names inside the span are in the evidence). A
reference whose loop shows no measurable added time leaves that mode not judged (INCONCLUSIVE). The increase in
percent against the 15% tier limit is reported, not judged. An unprofiled run or reference that fails is INFRA_ERROR;
a profiled run or reference that fails, or records no kernels, is a failure.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INCONCLUSIVE, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler import _reference_cost as reference_cost
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, fnum, gpus, kv, median, no_result, torch_precondition

MODES = ("none", "kernel_rccl", "sys")
OPTS = {"kernel_rccl": ["--kernel-trace", "--rccl-trace"], "sys": ["--sys-trace"]}
ROUNDS = 3
TIER_PCT = 15.0  # reported, not judged
REF_FACTOR = reference_cost.REF_FACTOR  # "clearly above" the reference cost


def step_ms(run: dict) -> float | None:
    return fnum(kv(run.get("line")).get("step_median_ms_max_rank"))


def per_step(run: dict, ranks: int) -> tuple[float, float] | None:
    """(kernel records, API records) per step of one rank (None without kernel records)."""
    k, steps = fnum(run.get("kernels_all_ranks")), fnum(run.get("steps_per_rank"))
    a = fnum(run.get("api_all_ranks")) or 0.0
    return (k / ranks / steps, a / ranks / steps) if k and steps and ranks else None


def judge(res: dict, ranks: int, refs: dict[str, reference_cost.Reference]) -> Verdict:  # noqa: C901 - per mode
    """res: {mode: [run, ...]} from the driver; refs: the measured reference of each profiled mode."""
    bad, ev, rep, metrics = [], {"ranks": ranks}, [], {}
    for m, ref in refs.items():
        if not ref.known and not ref.profiled_failed and not ref.unmeasurable:
            return Verdict(INFRA_ERROR, reason=f"the reference loop ({m}): {ref.problem}")
    base = res.get("none") or []
    if not base or any(r.get("rc") != 0 or step_ms(r) is None for r in base):
        return Verdict(INFRA_ERROR, reason=f"unprofiled runs failed: {[(r.get('rc'), r.get('line')) for r in base]}")
    t0 = [float(step_ms(r) or 0) for r in base]
    med0, noise = float(median(t0) or 0), max(t0) - min(t0)
    ev.update(step_ms_none=t0, noise_ms=round(noise, 3))
    band, not_judged = [], []
    for m in MODES[1:]:
        runs = res.get(m) or []
        failed = [r for r in runs if r.get("rc") != 0 or step_ms(r) is None]
        if not runs or failed:
            bad.append(Finding(m, "torchrun_job_failed", str([(r.get("rc"), r.get("line")) for r in failed or runs])))
            continue
        eps = [per_step(r, ranks) for r in runs]
        if any(e is None for e in eps):
            bad.append(
                Finding(m, "no_kernel_records", f"kernel records per run: {[r.get('kernels_all_ranks') for r in runs]}")
            )
            continue
        ref = refs.get(m) or reference_cost.Reference(problem="not measured", profiled_failed=True)
        ev[f"top_api_in_steps_{m}"] = runs[0].get("top_api")
        if ref.unmeasurable:
            not_judged.append(f"{m}: {ref.problem}")
            continue
        if not ref.known:
            bad.append(Finding(m, "reference_loop_failed_under_the_profiler", f"{OPTS[m]}: {ref.problem}"))
            continue
        tm = float(median([step_ms(r) for r in runs]) or 0)
        kps = float(median([e[0] for e in eps if e]) or 0)
        aps = float(median([e[1] for e in eps if e]) or 0)
        cost_us = float(ref.cost_us(kps, aps) or 0.0)
        excess = tm - med0
        j = reference_cost.judge(excess * 1e3, cost_us, noise * 1e3, REF_FACTOR)
        allowed = float(j["allowed_us"] or 0.0) / 1e3
        pct = round(100 * (tm / med0 - 1), 1)
        ev.update(
            {
                f"step_ms_{m}": [step_ms(r) for r in runs],
                f"kernels_per_step_{m}": round(kps, 1),
                f"api_records_per_step_{m}": round(aps, 1),
                f"kernels_whole_run_{m}": [r.get("kernels_whole_run") for r in runs],
                f"reference_{m}": ref.text(),
                f"allowed_ms_{m}": round(allowed, 3),
                f"increase_pct_{m}": pct,
            }
        )
        metrics[f"step_increase_pct_{m}"] = pct
        if pct > TIER_PCT:
            rep.append(f"{m}: slowest rank's step +{pct}% over the {TIER_PCT:g}% tier limit (reported, not judged)")
        if j["state"] == "ok":
            continue
        detail = (
            f"step +{excess:.2f} ms, allowed {allowed:.2f} ms ({REF_FACTOR:g} x ({kps:.0f} kernels x "
            f"{ref.dispatch_us} us + {aps:.0f} API records x {ref.call_us} us)), noise {noise:.2f} ms"
        )
        if j["state"] == "over":
            bad.append(Finding(m, "step_cost_above_the_measured_reference", detail))
        else:
            band.append(f"{m}: {detail}")
    if bad:
        return Verdict.from_findings(bad, evidence=ev, reported=rep, metrics=metrics)
    if band:
        reason = "step increase above the measured reference only within the unprofiled spread: " + "; ".join(band)
        return Verdict(INCONCLUSIVE, reason=reason, evidence=ev, reported=rep, metrics=metrics)
    if not_judged:
        reason = "not judged: " + "; ".join(not_judged)
        return Verdict(INCONCLUSIVE, reason=reason, evidence=ev, reported=rep, metrics=metrics)
    return Verdict(PASS, evidence=ev, reported=rep, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:
    v = torch_precondition(ctx)
    if v:
        return v
    g = gpus(ctx)
    if len(g) < 4:
        return Verdict(UNSUPPORTED, reason=f"needs 4 GPUs (gpus={len(g)})")
    ranks = min(len(g), 8)
    refs = {
        m: reference_cost.measure(
            ctx,
            lambda out, m=m: [ctx.rocprofv3, *OPTS[m], "-d", out, "-o", "run", "--"],
            label=f"ref_{m}",
            python=ctx.torch_python,
            env={"ROCR_VISIBLE_DEVICES": str(g[0])},
        )
        for m in MODES[1:]
    }
    spec = {"python": ctx.torch_python, "workloads": ctx.staged["workloads"], "ranks": ranks, "rounds": ROUNDS}
    res, tail = drive(ctx, "concurrent_collectives.py", spec, timeout=3 * 5400)
    if res is None:
        return no_result("concurrent_collectives.py", tail)
    return judge(res, ranks, refs)

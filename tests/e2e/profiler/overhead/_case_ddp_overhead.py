# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""DDP training on every GPU (up to 8) with the profiler on every rank (drivers/ddp_bench.py under torchrun).

Per-rank output with the rank taken from torchrun (``--mpi-world-rank-variable RANK --mpi-world-size-variable
WORLD_SIZE``, ``-d .../%rank%``); 5 warm-up and 40 timed steps of a small transformer. The area's rounds
(``_rounds.run_rounds``): one discarded unprofiled warm-up job, then at least 3 rounds of three jobs in a seeded random
order per round (no profiler, rocprofv3 --kernel-trace, rocprofv3 --sys-trace; each limited to 1,800 s), up to 5 while
an interval straddles its limit. Measurement: the slowest rank's time of every timed step; a job's value is the median
of its steps, and the interval of the added time is the Student-t interval on the paired per-round differences
(``_rounds``). Trace records are counted inside the timed steps only (the driver's CLOCK_BOOTTIME span). Oracle: every
job exits 0 with the same loss; every traced job has kernel records inside the timed steps on every rank and no rank
holds fewer than 98% of the median rank's (the ranks launch the same kernels). The step is launch-bound (a few ms), so
time is judged against a reference measured in the same session under each mode's options (``_util.reference``, the
area's ``_reference_cost``): the cost per kernel dispatch plus HIP calls per kernel x the cost per traced call, both
measured (a DDP step makes several HIP runtime calls per kernel, which system trace also records). A mode FAILs when the
lower end of the added step time's interval is above twice kernels per rank per timed step x that reference, PASSes when
the upper end is within it, else INCONCLUSIVE; the tier limits (kernel trace 5%, system trace 15%) are reported with
their intervals, and start-up and finalization per mode apart from the steady state. An unprofiled job that fails or
gives no step time, fewer than 3 unprofiled step times, or a reference loop that fails without a profiler, is
INFRA_ERROR; a profiled job that exits non-zero is ``run_failed``. Needs at least 2 GPUs.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler import _rounds as rounds
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    control_failed,
    drivers,
    exit_finding,
    field,
    first_line,
    gpu_count_check,
    kernel_loss,
    med,
    num,
    nums,
    phase_report,
    phases,
    rank_counts,
    ranks,
    reference,
    round2,
    torch_check,
    torchrun,
    window_records,
)

RANK_VARS = ("--mpi-world-rank-variable", "RANK", "--mpi-world-size-variable", "WORLD_SIZE", "-o", "run")
LIMITS = {"kernel": 5.0, "sys": 15.0}
STEPS = 40


def judge(n: int, jobs: list[dict], refs: dict | None = None) -> Verdict:  # noqa: C901 - one block per check
    """s: {"mode", "round", "rc", "step", "steps", "loss", "per_rank": {rank: kernels in the timed steps}, "api_rank":
    {rank: API records in the timed steps} (traced jobs), "startup_s", "finalize_s"}; refs: the measured reference of
    each profiled mode (``_reference_cost.Reference``)."""
    by: dict[str, list[dict]] = {}
    for j in jobs:
        by.setdefault(j["mode"], []).append(j)
    ctl = control_failed(jobs, ok=lambda j: num(j["step"]) is not None)
    if ctl is not None:
        return ctl
    base = nums(j["step"] for j in by.get("none", []) if j["rc"] == 0)
    if len(base) < rounds.MIN_ROUNDS:
        return Verdict(INFRA_ERROR, reason=f"the unprofiled DDP jobs gave {len(base)} step times")
    refs = refs or {}
    for m, ref in refs.items():
        if not ref.known and not ref.profiled_failed and not ref.unmeasurable:
            return Verdict(INFRA_ERROR, reason=f"the {m} reference loop: {ref.problem}")
    bad: list[Finding] = [
        f for j in jobs if j["mode"] != "none" and (f := exit_finding(j["rc"], f"{j['mode']}_{j['round']}"))
    ]
    losses = {j["loss"] for j in jobs if j["rc"] == 0}
    if len(losses) > 1:
        bad.append(Finding("", "loss_changed", ",".join(f"{j['mode']}_{j['round']}={j['loss']}" for j in jobs)))
    ev: dict = {"ranks": n, "step_ms": med(base), "rounds": max((j["round"] for j in jobs), default=0)}
    pev, reported = phase_report(jobs, ("none", *LIMITS))
    ev.update(pev)
    comps: dict[str, dict] = {}
    not_judged: list[str] = []
    for m, lim in LIMITS.items():
        good = [j for j in by.get(m, []) if j["rc"] == 0]
        trace_bad = []
        for j in good:
            for p in kernel_loss(rank_counts(j["per_rank"], n)):
                check = f"no_kernel_records_under_{m}" if p.endswith("no_kernel_records") else "kernel_records_lost"
                trace_bad.append(Finding(f"{m}_{j['round']}", check, p))
        if trace_bad:  # an untraced or lossy run is not judged on time
            bad += trace_bad
            continue
        ref = refs.get(m)
        if ref is not None and ref.unmeasurable:
            not_judged.append(f"{m}_dispatch_cost ({ref.problem})")
            continue
        if ref is None or not ref.known:
            bad.append(Finding(m, "reference_loop_failed_under_the_profiler", ref.problem if ref else "not measured"))
            continue
        tier = rounds.evaluate(jobs, "none", m, "step", lim, steps_key="steps")
        kps = med((med(list(rank_counts(j["per_rank"], n).values())) or 0) / STEPS for j in good)
        aps = med((med(list((j.get("api_rank") or {}).values())) or 0) / STEPS for j in good) or 0.0
        ref_us = ref.cost_us(kps or 0.0, aps)
        if not kps or ref_us is None:
            bad.append(Finding(m, "dispatch_cost_unknown", f"kernels per step {kps}"))
            continue
        added = rounds.added_cost(jobs, "none", m, "step", round(2e-3 * ref_us, 4), steps_key="steps")
        comps[f"{m}_dispatch_cost"] = added
        us = round2(1e3 * added["point"] / kps) if added["point"] is not None else None
        ev.update(rounds.evidence(f"{m}_tier", tier))
        ev.update({f"{m}_kernels_per_step": kps, f"{m}_api_records_per_step": aps, f"{m}_reference": ref.text()})
        ev.update({f"{m}_added_us_per_dispatch": us, f"{m}_reference_us_per_dispatch": round2(ref_us / kps)})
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
    n = ranks(ctx)
    bad = gpu_count_check(ctx, n, 2)
    if bad:
        return bad
    refs = {m: reference(ctx, [f"--{m}-trace"], label=f"ref_{m}", python=ctx.torch_python) for m in LIMITS}

    def one(m: str, r: int) -> dict:
        out = ctx.path(f"t_{m}_{r}")
        pre = [] if m == "none" else [ctx.rocprofv3, f"--{m}-trace", *RANK_VARS, "-d", f"{out}/%rank%", "--"]
        cmd = torchrun(ctx, n, pre, [drivers(ctx, "ddp_bench.py"), "--steps", str(STEPS)], (29500, 2000))
        rr = ctx.run(cmd, cwd=ctx.work, timeout=1800, label=f"{m}_{r}")
        line = first_line(rr.output, "DDP")
        recs = window_records(ctx, out, line) if m != "none" else {}
        per = {k: v.get("kernel", 0) for k, v in recs.items()}
        api = {k: v.get("api", 0) for k, v in recs.items()}
        ctx.rm(out)
        ctx.log(f"mode={m} round={r} rc={rr.rc} kernels_per_rank={per} api_records_per_rank={api} {line[:400]}")
        return {
            "mode": m,
            "round": r,
            "rc": rr.rc,
            "step": field(line, "step_median_ms_max_rank"),
            "steps": field(line, "steps_ms"),
            "loss": field(line, "loss"),
            "per_rank": per,
            "api_rank": api,
            **phases(line, rr.duration),
        }

    _, v = rounds.run_rounds(
        ctx.log, ("none", *LIMITS), one, lambda js: judge(n, js, refs), warmup=("none",), tag="ddp"
    )
    return v

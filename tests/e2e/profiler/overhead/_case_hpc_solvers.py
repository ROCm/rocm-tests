# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Iterative-solver mini-apps under the profiler (hpc_solvers).

cg: conjugate gradient on the 2D Poisson matrix, 7 short dependent kernels per iteration. streams: the same independent
kernels on 1 stream and on 4; the time ratio is the concurrency the GPU delivers. Per app the area's rounds
(``_rounds.run_rounds``): one discarded unprofiled warm-up run, then ROCM_TEST_PROFILER_REPEATS rounds (default 5) of an
unprofiled, a ``--kernel-trace`` and a ``--sys-trace`` run (CSV) in a seeded random order per round, 2 more while an
interval straddles its limit.
Oracle: identical results in every run (residual, checksum); every traced run has kernel records and none holds fewer
than 98% of the app's median traced run (the same work every run); cg iterations per second under kernel trace within 2%
of unprofiled (lightweight tier, rate metric); stream concurrency under kernel trace at least 90% of unprofiled (overlap
kept: a rate overhead of at most 11.11%). PASS when the upper end of the paired interval (``_rounds``) is within the
limit, FAIL when its lower end is above it, else INCONCLUSIVE. System trace is reported with its intervals. Every run
must exit 0: a profiled run that exits non-zero is ``run_failed`` (also when it printed its result first), an
unprofiled one INFRA_ERROR. Fewer than 3 unprofiled runs with a result is INFRA_ERROR; a profiled run without one fails.
A traced run killed by SIGSEGV whose output names rocprofiler-sdk's signal pool release is the known signal-pool crash
(its exit, missing result and records); any other failed run is new.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler import _rounds as rounds
from tests.e2e.profiler._constants import SIGNAL_POOL_RELEASE, repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import field, first_line, kernel_loss, med, nums, records

APPS = (("cg", "iter_per_s", "rel_residual"), ("streams", "concurrency", "checksum"))
MODES = ("none", "kernel", "sys")
LIMIT = 2.0
KEPT_MIN = 0.9
KEPT_LIMIT = round(100 * (1 / KEPT_MIN - 1), 2)


def judge(jobs: list[dict]) -> Verdict:
    """jobs: {"app", "mode", "round", "rc", "value" (cg iterations per second, streams concurrency), "check",
    "kernels" (traced), "pool_crash" (the run died in the signal pool's release)}."""
    pool = SIGNAL_POOL_RELEASE.key
    ev: dict = {}
    bad: list[Finding] = []
    comps: dict[str, dict] = {}
    reported: list[str] = []
    for app, _key, _chk in APPS:
        aj = [j for j in jobs if j["app"] == app]
        if not aj:
            continue
        nf = [f"round {j['round']} rc={j['rc']}" for j in aj if j["mode"] == "none" and j.get("rc", 0) != 0]
        if nf:
            return Verdict(INFRA_ERROR, reason=f"unprofiled {app} runs failed ({', '.join(nf)})", evidence=ev)
        bad += [
            Finding(
                f"{app}_{j['mode']}_{j['round']}", "run_failed", f"rc={j['rc']}", pool if j.get("pool_crash") else None
            )
            for j in aj
            if j["mode"] != "none" and j.get("rc", 0) != 0
        ]
        if len(nums(j["value"] for j in aj if j["mode"] == "none")) < rounds.MIN_ROUNDS:
            return Verdict(INFRA_ERROR, reason=f"unprofiled {app} runs without a result", evidence=ev)
        for m in ("kernel", "sys"):
            mj = [j for j in aj if j["mode"] == m]
            noval = [j for j in mj if not nums([j["value"]])]
            if noval:
                key = pool if all(j.get("pool_crash") for j in noval) else None
                bad.append(Finding(app, f"{m}_runs_without_a_result", f"{len(noval)} of {len(mj)}", key))
            crashed = [j for j in mj if j.get("pool_crash")]
            if crashed:  # a crashed run's lost records are that crash's (its exit finding above)
                bad += [
                    Finding(app, "kernel_records", f"{m}_run{j['round']}: died in the signal pool", pool)
                    for j in crashed
                ]
            bad += [
                Finding(app, "kernel_records", p)
                for p in kernel_loss({f"{m}_run{j['round']}": j["kernels"] for j in mj if not j.get("pool_crash")})
            ]
        if len({j["check"] for j in aj}) > 1:
            bad.append(Finding(app, "results_differ", str(sorted({j["check"] for j in aj}))))
        ev[f"{app}_none"] = med(j["value"] for j in aj if j["mode"] == "none")
        if app == "cg":
            comps["cg_kernel_overhead"] = rounds.evaluate(aj, "none", "kernel", "value", LIMIT, kind="rate")
            sysc = rounds.evaluate(aj, "none", "sys", "value", None, kind="rate")
        else:
            comps["streams_overlap_lost_under_kernel_trace"] = rounds.evaluate(
                aj, "none", "kernel", "value", KEPT_LIMIT, kind="rate"
            )
            sysc = rounds.evaluate(aj, "none", "sys", "value", None, kind="rate")
        ev.update(rounds.evidence(f"{app}_sys", sysc))
        reported.append(f"{app} system trace: {sysc['text']} (reported)")
    return rounds.conclude(bad, comps, evidence_=ev, reported=reported).mark_checked(pool)


def run(ctx: CaseContext) -> Verdict:
    b = ctx.binaries["hpc_solvers"]
    n = max(rounds.MIN_ROUNDS, repeats(5))
    alljobs: list[dict] = []
    for app, key, chk in APPS:

        def one(m: str, r: int, app: str = app, key: str = key, chk: str = chk) -> dict:
            out = ctx.path(f"t_{app}_{m}_{r}")
            pre = [] if m == "none" else [ctx.rocprofv3, f"--{m}-trace", "-f", "csv", "-d", out, "-o", "run", "--"]
            rr = ctx.run([*pre, b, app], cwd=ctx.work, timeout=1200, label=f"{app}_{m}_{r}")
            line = first_line(rr.output, "SOLVER")
            k = records(ctx, "trace_kernels", out).get("kernels", 0) if m != "none" else None
            ctx.rm(out)
            ctx.log(f"{app} {m} round {r}: {line} kernel_records={k}")
            return {
                "app": app,
                "mode": m,
                "round": r,
                "rc": rr.rc,
                "value": field(line, key),
                "check": field(line, chk),
                "kernels": k,
                "pool_crash": m != "none" and SIGNAL_POOL_RELEASE.matches(rr.rc, rr.output),
            }

        jobs, _ = rounds.run_rounds(
            ctx.log, MODES, one, judge, warmup=("none",), tag=f"{app}:", min_rounds=n, rounds_cap=n + 2
        )
        alljobs += jobs
    return judge(alljobs)

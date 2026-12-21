# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""HPC-style mini-apps with long kernels under kernel trace (hpc_miniapps).

A 2D Jacobi stencil (16384 x 16384, about 0.7 ms per kernel on MI325X; 200 steps) and XSBench-like Monte Carlo lookups
(about 20 ms per kernel; 50 steps), step counts scaled by CUs / 228 (at least 5). Per app the area's rounds
(``_rounds.run_rounds``): one discarded unprofiled and one discarded kernel-trace run (warm-up), then
ROCM_TEST_PROFILER_REPEATS rounds (default 5) of an unprofiled run and a ``rocprofv3 --kernel-trace`` run (CSV) in a
seeded random order per round, 2 more while the interval straddles the limit. A run's value is its hipEvent time per
step (warm-up kernels excluded by the app); every kernel of the run is counted, so the trace check is exact without a
timed window. Oracle per app: the result (check value) is the same in every run; every kernel is recorded (steps + 3
warm-up kernels of the app's kernel per traced run); time per step under kernel trace within 2% of unprofiled
(lightweight tier): PASS when the upper end of the paired interval (``_rounds``) is within it, FAIL when its lower end
is above it, else INCONCLUSIVE; the traced median kernel duration within 2% (or 20 us) of the hipEvent median of the
same run. Every run must exit 0: a profiled run that exits non-zero is ``run_failed`` (also when it printed its result
first: a crash or abort at exit), an unprofiled one INFRA_ERROR. Fewer than 3 unprofiled runs with a result is
INFRA_ERROR.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler import _rounds as rounds
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import field, first_line, med, num, nums, records, scaled

APPS = (("stencil", 200, "jacobi"), ("montecarlo", 50, "lookups"))
LIMIT = 2.0


def duration_ok(traced_ms: float, event_ms: float | None) -> bool:
    e = event_ms or 0.0
    lim = 0.02 * e if 0.02 * e > 0.02 else 0.02
    return abs(traced_ms - e) <= lim


def judge(jobs: list[dict]) -> Verdict:
    """jobs: {"app", "mode" (none|kernel), "round", "rc", "step_ms", "check", "kernels_ok" (kernel), "duration"
    ("ok" or "<traced>/<event>", kernel)}."""
    ev: dict = {}
    bad: list[Finding] = []
    comps: dict[str, dict] = {}
    for app in sorted({j["app"] for j in jobs}):
        aj = [j for j in jobs if j["app"] == app]
        nf = [f"round {j['round']} rc={j['rc']}" for j in aj if j["mode"] == "none" and j.get("rc", 0) != 0]
        if nf:
            return Verdict(INFRA_ERROR, reason=f"app {app}: unprofiled runs failed ({', '.join(nf)})")
        bad += [
            Finding(f"{app}_{j['mode']}_{j['round']}", "run_failed", f"rc={j['rc']}")
            for j in aj
            if j["mode"] != "none" and j.get("rc", 0) != 0
        ]
        base = nums(j["step_ms"] for j in aj if j["mode"] == "none")
        if len(base) < rounds.MIN_ROUNDS:
            return Verdict(INFRA_ERROR, reason=f"app {app}: unprofiled runs without a result ({len(base)} with one)")
        prof = [j for j in aj if j["mode"] == "kernel"]
        noval = sum(1 for j in prof if num(j["step_ms"]) is None)
        if noval:
            bad.append(Finding(app, "profiled_runs_without_a_result", f"{noval} of {len(prof)}"))
        if len({j["check"] for j in aj if j["check"]}) != 1:
            bad.append(Finding(app, "results_differ", str(sorted({j["check"] for j in aj}))))
        missing = sum(1 for j in prof if not j.get("kernels_ok"))
        if missing:
            bad.append(Finding(app, "kernel_records_missing", f"in {missing} runs"))
        derr = [j["duration"] for j in prof if j.get("duration") != "ok"]
        if derr:
            bad.append(Finding(app, "traced_duration_off", f"in {len(derr)} runs: {derr}"))
        ev.update({f"{app}_step_ms": med(base), f"{app}_duration_mismatch_runs": len(derr)})
        comps[f"{app}_overhead"] = rounds.evaluate(aj, "none", "kernel", "step_ms", LIMIT)
    return rounds.conclude(bad, comps, evidence_=ev)


def run(ctx: CaseContext) -> Verdict:
    b = ctx.binaries["hpc_miniapps"]
    n = max(rounds.MIN_ROUNDS, repeats(5))
    cu = int(ctx.hw().get("cu_count") or 0)
    alljobs: list[dict] = []
    for app, steps0, kname in APPS:
        steps = scaled(steps0, 5, cu)

        def one(mode: str, r: int, app: str = app, steps: int = steps, kname: str = kname) -> dict:
            d = ctx.path(f"t_{app}_{mode}_{r}")
            pre = [] if mode == "none" else [ctx.rocprofv3, "--kernel-trace", "-f", "csv", "-d", d, "-o", "run", "--"]
            rr = ctx.run([*pre, b, app, str(steps)], cwd=ctx.work, timeout=1200, label=f"{app}_{mode}_{r}")
            line = first_line(rr.output, "HPC")
            job = {
                "app": app,
                "mode": mode,
                "round": r,
                "rc": rr.rc,
                "step_ms": field(line, "step_ms"),
                "check": field(line, "check"),
            }
            if mode == "kernel":
                dur = records(ctx, "durations", d, kname)
                evm = num(field(line, "event_ms_median"))
                tmed = float(dur.get("median_ms") or 0.0)
                job["kernels_ok"] = dur.get("n") == steps + 3
                job["duration"] = "ok" if duration_ok(tmed, evm) else f"{tmed:.4f}/{evm or 0:.4f}"
            ctx.rm(d)
            ctx.log(f"{app} {mode} round {r}: steps={steps} {line} {job.get('duration', '')}")
            return job

        jobs, _ = rounds.run_rounds(
            ctx.log,
            ("none", "kernel"),
            one,
            judge,
            warmup=("none", "kernel"),
            tag=f"{app}:",
            min_rounds=n,
            rounds_cap=n + 2,
        )
        alljobs += jobs
    return judge(alljobs)

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Overhead of rocprofv3 modes on one PyTorch workload, baseline against profiled (drivers/run_overhead.py).

Measurement (drivers/run_overhead.py): every round runs the baseline and each mode once as its own process, in a
shuffled order (the area's seed, ``_rounds.seed``: ROCM_TEST_PROFILER_SEED, else one per session, printed), so drift
spreads evenly; ROCM_TEST_PROFILER_REPEATS rounds (default 5). The environment of every run is identical except for the
rocprofv3 prefix (``--env`` values go to every run, the baseline included). Each run is reduced to the median of its
steady-state iteration times (10 warm-up and 50 measured iterations, inside a ROCTx range ``rpo:measure``); overhead is
the ratio of the run medians with a bootstrap 95% confidence interval over runs. Start-up (setup), wall time,
rocprofv3's own phases, peak RSS and CPU time (user + system seconds of each run, medians, ``<mode>_cpu_overhead_pct``)
are reported separately; a mode whose runs ran on another queue path than the mode names is a reported line. ``no_sdk``
(ROCPROFILER_REGISTER_ENABLED=0, in the default modes) is the true no-SDK reference: plain PyTorch loads rocprofiler-sdk
through Kineto, so the baseline is an SDK-loaded process; every mode is also reported against it, and the mode itself
judges that always-loaded cost (the baseline against the no-SDK runs, limit 1%, tier T0b, on the gated workloads).

Per mode: PASS when the upper CI bound is within its limit, FAIL when the lower bound exceeds it, INCONCLUSIVE when the
interval straddles it or a side has fewer than 5 usable runs (with 3 runs per side the bootstrap interval covers only
about 90% at the limit, with 5 about 97%; the reason names the run count), report-only without a limit. Limits apply to
the gated workloads (gemm, transformer_train): Kineto's always-loaded SDK 1% (no_sdk), SDK loaded but not collecting 1%,
ROCTx 2%, kernel trace 5%, HIP runtime and system trace 15%; a workload-qualified ``--threshold`` gates a report-only
workload. A traced run whose trace has no kernel records, misses the measured range or loses kernels of it (for every
workload: each kernel-tracing mode must hold the kernels per measured iteration of the mode with the most), a crash, a
timeout or a wrong workload result makes its mode FAIL; the finding says which (trace_incomplete, run_failed, hung,
overhead). Each run is stopped at two thirds of the case's stall limit (``--timeout``; run_overhead prints a line when
each run starts), so a hung profiled run is the mode's ``hung`` finding rather than a stalled measurement; the command's
own limit is sized from modes x rounds x that limit. ROCM_TEST_PROFILER_REPEATS below 5 is raised to 5. Fewer than 2
usable baseline runs: the workload itself failed (INFRA_ERROR). Failed ``no_sdk`` runs (no profiler) leave the
always-loaded cost not judged: INFRA_ERROR unless a profiled mode FAILs.

Case verdict: FAIL if any mode FAILs, INCONCLUSIVE if any mode is INCONCLUSIVE, else PASS (report-only modes pass).
Modes the GPU lacks (pc_sampling without host-trap PC sampling, pmc without SQ_WAVES and GRBM_COUNT) are not run and
reported; only unsupported modes left: TEST PLATFORM skip.
"""

from __future__ import annotations

import json
from typing import Any

from framework.reporting.allure_reporter import attach_json
from tests.common.profiler import hw_profile
from tests.common.profiler.verdict import FAIL, INCONCLUSIVE, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler import _rounds as rounds
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import drivers, torch_check

# a gated verdict needs 5 usable runs per side (fewer: INCONCLUSIVE; drivers/rocprof_overhead/stats.py MIN_RUNS);
# ROCM_TEST_PROFILER_REPEATS below it is raised to it
MIN_REPEATS = 5
# each run is stopped at RUN_LIMIT_FRACTION of the case's stall limit (run_overhead prints a line when a run starts and
# when it ends, so a hung run is stopped and judged as hung before the stall watcher stops the whole measurement);
# RUN_MARGIN_S per run covers the reap after a kill, the trace checks and the clean-up
RUN_LIMIT_FRACTION = 2 / 3
RUN_MARGIN_S = 120
NO_SDK = "no_sdk"  # the unprofiled no-SDK reference (ROCPROFILER_REGISTER_ENABLED=0): a control, not a profiled mode
DEFAULT_MODES = ("baseline", "no_sdk", "sdk_idle", "marker", "kernel", "hip_runtime", "sys", "sys_inline")
MODE_VERDICTS = ("PASS", "FAIL", "INCONCLUSIVE", "REPORT_ONLY")


def split_args(args: tuple[str, ...]) -> tuple[str, list[str], list[str]]:
    """(workload, modes, extra run_overhead.py arguments) from a case's args."""
    workload, rest = args[0], list(args[1:])
    modes, extra, i = list(DEFAULT_MODES), [], 0
    while i < len(rest):
        if rest[i] == "--modes":
            j = i + 1
            while j < len(rest) and not rest[j].startswith("--"):
                j += 1
            modes, i = rest[i + 1 : j], j
        else:
            extra.append(rest[i])
            i += 1
    return workload, modes, extra


def unsupported_modes(modes: list[str], prof: dict) -> list[str]:
    """Modes this GPU cannot run; none when the counter list is unknown (rocprofv3-avail failed: run them all)."""
    have = set(prof.get("counters", []))
    needs = {
        "pc_sampling": hw_profile.supports("pcs_host_trap", prof),
        "pmc": {"SQ_WAVES", "GRBM_COUNT"} <= have,
    }
    return [m for m in modes if have and not needs.get(m, True)]


def mode_evidence(e: dict) -> str:
    v = e.get("verdict", "?")
    pct = (e.get("iteration_time") or {}).get("overhead_pct")
    s = f"{v}:{pct:+.1f}%" if isinstance(pct, (int, float)) else str(v)
    if e.get("problems"):
        s += "(" + e["problems"][0].replace(" ", "_")[:40] + ")"
    vs = e.get("vs_no_sdk_overhead_pct")
    if isinstance(vs, (int, float)):
        s += f"/vs_no_sdk:{vs:+.1f}%"
    return s


def limits(n_modes: int, rounds: int, stall: float) -> tuple[int, int]:
    """(seconds per run, seconds for the whole run_overhead command): each run stops at RUN_LIMIT_FRACTION of the stall
    limit; the command gets every run's limit plus RUN_MARGIN_S, and 30 minutes for start-up and the summary."""
    per = max(60, int(stall * RUN_LIMIT_FRACTION))
    return per, n_modes * rounds * (per + RUN_MARGIN_S) + 1800


def finding(mode: str, problems: list[str], evidence: str) -> Finding:
    """The finding of a FAILed mode, named by what failed: records lost or missing (trace_incomplete), a run stopped at
    its time limit (hung), a run that crashed or computed a wrong result (run_failed), else the time (overhead)."""
    text = " ".join(problems)
    if "kernel records" in text or "no trace output" in text or "trace unreadable" in text or "roctx range" in text:
        return Finding(mode, "trace_incomplete", f"{evidence}: {'; '.join(problems)}")
    if "(timeout)" in text:
        return Finding(mode, "hung", f"{evidence}: {'; '.join(problems)}")
    if problems:
        return Finding(mode, "run_failed", f"{evidence}: {'; '.join(problems)}")
    return Finding(mode, "overhead", evidence)


def judge(data: dict, modes: list[str], skipped: list[str]) -> Verdict:  # noqa: C901 - evidence, then outcome
    """Case verdict from run_overhead.py's summary.json."""
    ev: dict[str, str] = {}
    metrics: dict[str, float] = {}
    results: dict[str, str] = {}
    problems: dict[str, list[str]] = {}
    paths: dict[str, dict] = {}
    per_side: dict[str, int] = {}
    for wl in data.get("workloads", []):
        if "error" in wl:
            return Verdict(INFRA_ERROR, reason=f"baseline runs failed: {str(wl['error'])[:200]}")
        for mode, e in wl.get("modes", {}).items():
            results[mode] = e.get("verdict", "?")
            ev[mode] = mode_evidence(e)
            problems[mode] = list(e.get("problems") or [])
            it = e.get("iteration_time") or {}
            if isinstance(it.get("n_baseline"), int) and isinstance(it.get("n_profiled"), int):
                per_side[mode] = min(it["n_baseline"], it["n_profiled"])
            for key, name in (("overhead_pct", "overhead_pct"), ("ci_pct", "ci")):
                v = it.get(key)
                if isinstance(v, (int, float)):
                    metrics[f"{mode}_{name}"] = float(v)
                elif isinstance(v, list) and len(v) == 2:
                    metrics[f"{mode}_ci_low_pct"], metrics[f"{mode}_ci_high_pct"] = float(v[0]), float(v[1])
            for key in (
                "added_us_per_unit",
                "wall_overhead_pct",
                "setup_overhead_pct",
                "vs_no_sdk_overhead_pct",
                "cpu_overhead_pct",
            ):
                if isinstance(e.get(key), (int, float)):
                    metrics[f"{mode}_{key}"] = float(e[key])
        base = wl.get("baseline") or {}
        if isinstance(base.get("vs_no_sdk_overhead_pct"), (int, float)):
            ev["baseline_vs_no_sdk"] = f"{base['vs_no_sdk_overhead_pct']:+.1f}%"
            metrics["baseline_vs_no_sdk_pct"] = float(base["vs_no_sdk_overhead_pct"])
        if isinstance(base.get("host_median_s"), (int, float)):
            metrics["baseline_iteration_ms"] = float(base["host_median_s"]) * 1e3
        if isinstance(base.get("cpu_s"), (int, float)):
            metrics["baseline_cpu_s"] = float(base["cpu_s"])
        paths.update({m: e for m, e in wl.get("modes", {}).items() if e.get("queue_path_as_expected") is False})
    ev.update({m: "TEST PLATFORM: not supported" for m in skipped})
    ver = data.get("meta", {}).get("rocprofv3_version", "?")
    ev["rocprofv3"] = ver.split("version:", 1)[-1].split("|")[0].strip() if "version:" in ver else ver
    kw: dict[str, Any] = {"evidence": {"modes": ev}, "metrics": metrics}
    if not results and [m for m in modes if m != "baseline"]:
        return Verdict(INFRA_ERROR, reason="run_overhead.py's summary has no mode results", **kw)
    unknown = sorted({v for v in results.values() if v not in MODE_VERDICTS})
    if unknown:
        return Verdict(INFRA_ERROR, reason=f"unknown mode verdicts {unknown}", **kw)
    reported = [f"{m}: {ev[m]}" for m, v in results.items() if v == "REPORT_ONLY"]
    reported += [
        f"{m}: ran on the {','.join(e.get('queue_path_observed') or []) or 'unseen'} queue path, the mode's default is "
        f"{e.get('queue_path_expected')} (an --env setting of the case or the environment can change it)"
        for m, e in paths.items()
    ]
    if skipped:
        reported.append(f"not run (not supported on this GPU): {','.join(skipped)}")
    control = ""
    if results.get(NO_SDK) == "FAIL" and problems.get(NO_SDK):
        # its runs have no profiler: a failure is the environment's, and the always-loaded cost is not judged
        control = f"{NO_SDK} (unprofiled reference) runs failed: {'; '.join(problems[NO_SDK])[:300]}"
        del results[NO_SDK]
        reported.append(f"{control}; the always-loaded SDK cost is not judged")
    fails = [m for m, v in results.items() if v == "FAIL"]
    if fails:
        return Verdict(FAIL, findings=[finding(m, problems.get(m, []), ev[m]) for m in fails], reported=reported, **kw)
    if control:
        return Verdict(INFRA_ERROR, reason=control, reported=reported, **kw)
    incon = [m for m, v in results.items() if v == "INCONCLUSIVE"]
    if incon:

        def why(m: str) -> str:
            n = per_side.get(m)
            if n is not None and n < MIN_REPEATS:
                return f"{m} {ev[m]}: only {n} usable runs on a side, a verdict needs {MIN_REPEATS}"
            return f"{m} {ev[m]}: the confidence interval straddles the limit"

        return Verdict(INCONCLUSIVE, reason="; ".join(why(m) for m in incon), reported=reported, **kw)
    return Verdict(PASS, reported=reported, **kw)


def run(ctx: CaseContext) -> Verdict:
    workload, modes, extra = split_args(ctx.case.args)
    bad = torch_check(ctx)
    if bad:
        return bad
    skipped = unsupported_modes(modes, ctx.hw())
    modes = [m for m in modes if m not in skipped]
    if skipped and all(m == "baseline" for m in modes):
        return Verdict(UNSUPPORTED, reason=f"{','.join(skipped)} not supported on {ctx.hw().get('gfx') or 'this GPU'}")
    out = ctx.path("overhead")
    n_rounds = max(MIN_REPEATS, repeats(5))
    per_run, total = limits(len(modes), n_rounds, ctx.case.stall)
    cmd = [
        ctx.torch_python,
        drivers(ctx, "run_overhead.py"),
        "-w",
        workload,
        "-m",
        *modes,
        "-r",
        str(n_rounds),
        "--timeout",
        str(per_run),
        "--seed",
        str(rounds.seed()),
        "--device",
        "0",
        "--python",
        ctx.torch_python,
        "--rocprofv3",
        ctx.rocprofv3,
        "-o",
        out,
        *extra,
    ]
    if ctx.keep_outputs:
        cmd.append("--keep-traces")
    rr = ctx.run(cmd, cwd=ctx.work, timeout=total, label="run_overhead")
    got = ctx.sh(f"cat {out}/summary.json")
    if not got.ok or not got.stdout.strip():
        return Verdict(INFRA_ERROR, reason=f"run_overhead.py wrote no summary (rc {rr.rc}): {rr.output[-1500:]}")
    try:
        data = json.loads(got.stdout)
    except ValueError as e:
        return Verdict(INFRA_ERROR, reason=f"run_overhead.py's summary is not JSON ({e})")
    attach_json(json.dumps(data, indent=1), name="overhead_summary")
    md = ctx.sh(f"cat {out}/summary.md")
    if md.ok:
        ctx.log("\n" + md.stdout)
    v = judge(data, modes, skipped)
    failed = ctx.sh(
        f"for f in $(find {out} -name console.log | sort); do d=$(dirname $f); "
        f'[ -f $d/result.json ] || {{ echo "== $f"; tail -n 40 $f; }}; done'
    )
    if failed.stdout.strip():
        ctx.log("console tails of runs without a result:\n" + failed.stdout)
        v.evidence["runs_without_result"] = failed.stdout[-6000:]
    if not ctx.keep_outputs:
        ctx.rm(out)
    return v

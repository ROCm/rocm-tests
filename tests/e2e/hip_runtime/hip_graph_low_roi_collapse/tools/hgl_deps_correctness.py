# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tiny-kernel graphs with dependencies, and collapse correctness."""

from __future__ import annotations

import hgl_core as core
import hgl_profile as prof


def _structural_pass(v: core.Verdict, argv: list) -> dict:
    """Barrier counts with collapse on and off, read from the runtime log. They are exact."""
    plans = {}
    for mode in (2, 0):
        _, _, err = core.run_checked(argv, mode, log=True)
        core.require_gate_ran(err, f"DEBUG_HIP_GRAPH_MIN_OVERLAP={mode}")
        plans[mode] = core.sync_plan_totals(err)
        v.record(f"barriers.min_overlap_{mode}", plans[mode]["barriers"])
        v.record(f"signals.min_overlap_{mode}", plans[mode]["signals"])
    v.check(
        plans[2]["barriers"] == 0,
        f"collapse on should emit no cross-stream barrier packets for these shapes, got {plans[2]['barriers']}",
    )
    v.check(
        plans[0]["barriers"] > 0,
        f"collapse off should still emit barrier packets, got {plans[0]['barriers']}. "
        f"The comparison is not measuring anything.",
    )
    return plans


def _timing_pass(v: core.Verdict, args, argv: list) -> None:
    # launch_steady_us, not the per-call time: hipGraphLaunch is async, so per-call timing
    # measures submission until the queue saturates and the GPU drain rate afterwards,
    # which makes it depend on the launch count.
    on, _ = core.timed_runs(argv, 2, args.repeats, key="launch_steady_us")
    off, _ = core.timed_runs(argv, 0, args.repeats, key="launch_steady_us")
    for case, on_us in sorted(on.items()):
        v.record(f"launch_us.{case}", round(on_us, 3))
        v.check(on_us <= args.max_us, f"{case}: {on_us:.2f} us/launch exceeds the {args.max_us:.0f} us backstop")
        off_us = off.get(case)
        if not off_us:
            continue
        # Tracked within a loose allowance rather than required faster: collapse trades
        # barrier cost for lost overlap, so on shapes with real parallelism at this
        # granularity it is legitimately a wash.
        ratio = off_us / on_us
        v.record(f"speedup.{case}", round(ratio, 3))
        v.check(
            ratio >= args.min_ratio,
            f"{case}: collapse is {1 / ratio:.2f}x slower than multi-stream ({on_us:.2f} vs {off_us:.2f} us), "
            f"beyond the {1 / args.min_ratio:.2f}x allowance",
        )


def _api_ceiling(v: core.Verdict, args, argv: list) -> None:
    """Mean hipGraphLaunch cost as rocprofv3 sees it: the cost of the call itself."""
    db = prof.profile(argv, 2, mode="hip")
    if not db:
        v.check(False, "no rocprofv3 trace, so the us/launch ceiling could not be checked")
        return
    api = prof.hip_api_stats(db, "hipGraphLaunch")
    if not api:
        v.check(False, "rocprofv3 produced no hipGraphLaunch rows, so the us/launch ceiling could not be checked")
        return
    v.record("rocprof.hipGraphLaunch_calls", api["calls"])
    v.record("rocprof.hipGraphLaunch_us", round(api["avg_us"], 3))
    v.check(
        api["avg_us"] <= args.max_api_us,
        f"rocprofv3 reports {api['avg_us']:.2f} us per hipGraphLaunch, above the {args.max_api_us:.0f} us ceiling",
    )


def run_deps(args) -> None:
    """Tiny kernels with dependencies: collapse must remove the barriers."""
    v = core.Verdict("tiny_deps", args.out)
    argv = [core.binary("tiny_graph_deps"), "--launches", str(args.launches), "--warmup", str(args.warmup)]
    _structural_pass(v, argv)
    _timing_pass(v, args, argv)
    _api_ceiling(v, args, argv)
    v.finish()


def _check_results(v: core.Verdict, mode: int, rc: int, results: list) -> None:
    v.check(rc == 0, f"min_overlap={mode}: workload exited {rc}")
    for r in results:
        # Presence first: defaulting a missing count to 0 would turn "the workload never
        # reported" into "the workload reported no errors".
        if not v.check("failures" in r, f"min_overlap={mode}: {r.get('case')} reported no failure count"):
            continue
        v.record(f"failures.{r['case']}.min_overlap_{mode}", r["failures"])
        v.check(r["failures"] == 0, f"min_overlap={mode}: {r['case']} produced {r['failures']} wrong result(s)")


def run_correctness(args) -> None:
    """Same answers with collapse on and off, and faster with it on."""
    v = core.Verdict("correctness", args.out)
    argv = [core.binary("collapse_correctness"), "--iterations", str(args.iterations)]
    for mode in (2, 0):
        rc, results, err = core.run_checked(argv, mode, log=True)
        core.require_gate_ran(err, f"DEBUG_HIP_GRAPH_MIN_OVERLAP={mode}")
        _check_results(v, mode, rc, results)
    on, _ = core.timed_runs(argv, 2, args.repeats)
    off, _ = core.timed_runs(argv, 0, args.repeats)
    for case, on_us in sorted(on.items()):
        v.record(f"launch_us.{case}", round(on_us, 3))
        off_us = off.get(case)
        if not off_us:
            continue
        ratio = off_us / on_us
        v.record(f"speedup.{case}", round(ratio, 3))
        v.check(
            ratio >= core.RATIO_MIN,
            f"{case}: collapse-on throughput is not higher ({ratio:.2f}x, want >= {core.RATIO_MIN:.2f}x)",
        )
    v.finish()

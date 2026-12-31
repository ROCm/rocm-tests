# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Tiny-kernel graphs with dependencies, and collapse correctness."""

from __future__ import annotations

import hgl_core as core
import hgl_profile as prof


def _mode_label(mode: int | None) -> str:
    return "default" if mode is None else f"min_overlap_{mode}"


def _structural_pass(v: core.Verdict, argv: list) -> dict:
    """Plans must match the gate. Whether the flags still force each path is a warning."""
    plans = {}
    for mode in (None, 2, 0):
        label = _mode_label(mode)
        _, _, err = core.run_checked(argv, mode, log=True)
        if core.check_plans(v, err, label):
            plans[mode] = core.sync_plan_totals(err)
            v.record(f"barriers.{label}", plans[mode]["barriers"])
            v.record(f"signals.{label}", plans[mode]["signals"])
    if plans.get(2, {}).get("barriers"):
        v.warn(f"forcing collapse left {plans[2]['barriers']} barrier packets; the flags may no longer force it")
    if 0 in plans and not plans[0]["barriers"]:
        v.warn("forcing collapse off emitted no barrier packets, so the multi-stream timings may not be multi-stream")
    return plans


def _timing_pass(v: core.Verdict, args, argv: list) -> None:
    """The default path must stay near the faster of collapsed and multi-stream."""
    default, _ = core.timed_runs(argv, None, args.repeats, key="launch_steady_us")
    on, _ = core.timed_runs(argv, 2, args.repeats, key="launch_steady_us")
    off, _ = core.timed_runs(argv, 0, args.repeats, key="launch_steady_us")
    for case, us in sorted(default.items()):
        v.record(f"launch_us.{case}", round(us, 3))
        v.check(us <= args.max_us, f"{case}: {us:.2f} us/launch exceeds the {args.max_us:.0f} us backstop")
        on_us, off_us = on.get(case), off.get(case)
        if not (on_us and off_us):
            continue
        v.record(f"collapsed_us.{case}", round(on_us, 3))
        v.record(f"multistream_us.{case}", round(off_us, 3))
        # Tracked only. Collapse trades barrier cost for lost overlap and can be slower.
        v.record(f"speedup.{case}", round(off_us / on_us, 3))
        best = min(on_us, off_us)
        v.check(
            us <= best * args.max_default_ratio,
            f"{case}: the default path takes {us:.2f} us, {us / best:.2f}x the faster of collapsed "
            f"({on_us:.2f}) and multi-stream ({off_us:.2f}); allowance {args.max_default_ratio:.2f}x",
        )


def _api_ceiling(v: core.Verdict, args, argv: list) -> None:
    """Mean hipGraphLaunch cost as rocprofv3 sees it: the cost of the call itself."""
    db = prof.profile(argv, None, mode="hip")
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
    """The default path stays near the faster forced path, and plans match the gate."""
    v = core.Verdict("tiny_deps", args.out)
    argv = [core.binary("tiny_graph_deps"), "--launches", str(args.launches), "--warmup", str(args.warmup)]
    _structural_pass(v, argv)
    _timing_pass(v, args, argv)
    _api_ceiling(v, args, argv)
    v.finish()


def _check_results(v: core.Verdict, mode: int | None, rc: int, results: list) -> None:
    label = _mode_label(mode)
    v.check(rc == 0, f"{label}: workload exited {rc}")
    for r in results:
        # Presence first: defaulting a missing count to 0 would turn "the workload never
        # reported" into "the workload reported no errors".
        if not v.check("failures" in r, f"{label}: {r.get('case')} reported no failure count"):
            continue
        v.record(f"failures.{r['case']}.{label}", r["failures"])
        v.check(r["failures"] == 0, f"{label}: {r['case']} produced {r['failures']} wrong result(s)")


def run_correctness(args) -> None:
    """Same answers on the default path and with collapse forced on and off."""
    v = core.Verdict("correctness", args.out)
    argv = [core.binary("collapse_correctness"), "--iterations", str(args.iterations)]
    for mode in (None, 2, 0):
        rc, results, err = core.run_checked(argv, mode, log=True)
        core.check_plans(v, err, _mode_label(mode))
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
        if ratio < core.RATIO_MIN:
            v.warn(f"{case}: forced collapse is no longer faster ({ratio:.2f}x, expected >= {core.RATIO_MIN:.2f}x)")
    v.finish()

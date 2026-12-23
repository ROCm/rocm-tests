# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Doorbell stress: packets submitted back to back with no gaps."""

from __future__ import annotations

import hgl_core as core
import hgl_profile as prof


def _check_oracle(v: core.Verdict, results: list) -> list:
    """Every launch must land exactly once, checked on every repeat."""
    for r in results:
        case = r["case"]
        # Presence first, so a missing count is not read as a clean run.
        if v.check("dropped" in r and "duplicated" in r, f"{case}: workload reported no dropped/duplicated counts"):
            v.check(r["dropped"] == 0, f"{case}: {r['dropped']} launch(es) lost")
            v.check(r["duplicated"] == 0, f"{case}: {r['duplicated']} launch(es) landed more than once")
    return results


def _record_timings(v: core.Verdict, runs: list) -> None:
    modes = core.medians(runs)
    for case, us in sorted(modes.items()):
        v.record(f"per_launch_us.{case}", round(us, 3))
        v.record(f"spread_pct.{case}", round(core.spread_pct([r[case] for r in runs if case in r]), 2))
    # Cost of leaving gaps between dispatches, versus submitting with none.
    free = modes.get("gap_free")
    for name in ("gapped_1k", "gapped_256"):
        gapped = modes.get(name)
        if free and gapped:
            v.record(f"gap_overhead_pct.{name}", round(100.0 * (gapped - free) / free, 2))


def _counter_pass(v: core.Verdict, argv: list) -> None:
    """CP stall and idle behaviour under gap-free submission."""
    db = prof.profile(argv, 2, counters=["CPC_CPC_STAT_STALL", "CPC_CPC_STAT_IDLE"])
    if not db:
        v.check(False, "no rocprofv3 counters, so CP stall and polling could not be measured")
        return
    totals = prof.counter_totals(db)
    for cname, total in totals.items():
        v.record(f"cpc.{cname}", total)
    stall = totals.get("CPC_CPC_STAT_STALL")
    idle = totals.get("CPC_CPC_STAT_IDLE")
    # Zero idle is a plausible result rather than a failed read, since both counters
    # came back, so the ratio is simply undefined.
    if stall is not None and idle:
        v.record("cpc.stall_per_idle", round(stall / idle, 4))
    else:
        v.warn("CPC_CPC_STAT_IDLE read 0, so the stall-per-idle ratio is undefined; the raw counters still stand")


def run(args) -> None:
    v = core.Verdict("aql_stress", args.out)
    argv = [core.binary("aql_gap_stress"), "--count", str(args.count), "--watchdog", str(args.watchdog)]
    # The gapped modes pause on the host between dispatches, so their per-launch figure
    # carries the OS scheduler's sleep accuracy as well as the GPU's; hence the median.
    runs = []
    for _ in range(args.timing_repeats):
        rc, results, _ = core.run_checked(argv, 2)
        if not v.check(rc == 0, f"workload exited {rc}"):
            break
        runs.append(core.shape_timings(_check_oracle(v, results), "per_launch_us"))
    if not v.check(any(runs), "the workload produced no timings"):
        v.finish()
    _record_timings(v, runs)
    if not args.no_counters:
        _counter_pass(v, argv)
    v.finish()

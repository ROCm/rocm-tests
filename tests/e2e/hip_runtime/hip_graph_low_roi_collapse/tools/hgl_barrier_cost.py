# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Barrier packet cost: ordering holds, and what collapse is worth is tracked."""

from __future__ import annotations

import hgl_core as core
import hgl_profile as prof

# One execution path, so no cross-stream barriers exist to measure.
NO_BARRIER_TOPOLOGY = "chain"


def _check_ordering(v: core.Verdict, mode: int, results: list, run: str) -> None:
    # Per point, so a failure names the topology and granularity that broke rather than
    # only the exit code.
    for r in results:
        if "ordered" in r:
            v.check(
                r["ordered"],
                f"min_overlap={mode} {run}: {r.get('topology')} branches={r.get('branches')} "
                f"us={r.get('micros')} broke ordering",
            )


def _sweep_one_mode(v: core.Verdict, args, argv: list, mode: int) -> tuple[dict, int | None]:
    """Median launch time per point, and the barrier count when the log has plans."""
    # One pass with logging on to read the gate, kept out of the timings: AMD_LOG_LEVEL=5
    # costs about 10x per launch. Ordering is checked here and on every timed run, since
    # logging slows dispatch enough to hide a dropped dependency that a timed run catches.
    rc, results, err = core.run_checked(argv, mode, log=True)
    _check_ordering(v, mode, results, "logged pass")
    barriers = None
    if v.check(rc == 0, f"min_overlap={mode}: logged pass exited {rc}") and core.check_plans(
        v, err, f"min_overlap={mode}"
    ):
        barriers = core.sync_plan_totals(err)["barriers"]
        v.record(f"barriers.min_overlap_{mode}", barriers)

    cost_runs = []
    for rep in range(args.repeats):
        rc, results, _ = core.run_checked(argv, mode)
        _check_ordering(v, mode, results, f"timed run {rep + 1}")
        if not v.check(rc == 0, f"min_overlap={mode}: workload exited {rc}"):
            break
        # Keyed on granularity too: the workload emits one result per
        # (topology, branches, micros). launch_steady_us, not the per-call time, which
        # depends on the launch count once the queue saturates.
        cost_runs.append(
            {
                (r.get("topology", "all"), r["branches"], r["micros"]): r["launch_steady_us"]
                for r in results
                if all(k in r for k in ("branches", "micros", "launch_steady_us"))
            }
        )
    return core.medians(cost_runs), barriers


def _record_growth(v: core.Verdict, spread: dict) -> float | None:
    """Record the cost growth per series; return the finest granularity in the sweep."""
    by_series: dict = {}
    for (topo, branches, micros), us in spread.items():
        by_series.setdefault((topo, micros), []).append((branches, us))
    for (topo, micros), pairs in sorted(by_series.items()):
        pairs.sort()
        if len(pairs) >= 2:
            v.record(f"cost_growth.{topo}.{micros:g}us", round(pairs[-1][1] - pairs[0][1], 3))
    return min((m for _, m in by_series), default=None)


def _check_benefit(v: core.Verdict, args, spread: dict, collapsed: dict, finest: float | None) -> None:
    """Median collapse benefit across widths, per topology, at the finest granularity.

    Only the finest granularity, since coarser kernels run longer than their barriers
    take to arrange. The median over widths because neither extreme is reliable: at the
    widest, collapse serialises what it folds and that penalty can cancel the barrier
    saving, and a maximum reports the noisiest width. The narrowest width is left out:
    with one branch there are no barriers to remove.
    """
    gated = 0
    for topo in sorted({t for t, _, _ in spread}):
        if topo == NO_BARRIER_TOPOLOGY:
            continue
        deltas = {
            b: spread[(topo, b, finest)] - collapsed[(topo, b, finest)]
            for t, b, m in spread
            if t == topo and m == finest and (topo, b, finest) in collapsed
        }
        wider = [d for b, d in deltas.items() if b != min(deltas)]
        if len(wider) < 3:
            continue
        benefit = core.median_of(wider)
        v.record(f"collapse_benefit_us.{topo}.{finest:g}us", round(benefit, 3))
        gated += 1
        if benefit < args.min_barrier_growth_us:
            per_width = ", ".join(f"{b}br={deltas[b]:.1f}" for b in sorted(deltas))
            v.warn(
                f"{topo} at {finest:g}us: across {len(wider)} widths forced collapse is typically worth "
                f"{benefit:.2f} us, under {args.min_barrier_growth_us:.1f} (per width: {per_width})"
            )
    # Every branch above skips a topology silently, so without this a results field that
    # stopped being emitted would leave the test passing with its main check never run.
    v.check(
        gated > 0,
        f"the collapse benefit check never ran: no topology had three widths past the narrowest "
        f"with a median in both modes at the finest granularity ({finest})",
    )


def _record_deltas(v: core.Verdict, spread: dict, collapsed: dict) -> None:
    """What collapsing is worth at each point: spread minus collapsed, positive meaning faster."""
    for key, spread_us in sorted(spread.items()):
        collapsed_us = collapsed.get(key)
        if not collapsed_us:
            continue
        topo, branches, micros = key
        v.record(f"collapse_delta_us.{topo}.{branches}x{micros:g}us", round(spread_us - collapsed_us, 3))


def _barrier_overhead(v: core.Verdict, exe: str, trace_launches: int) -> None:
    """Extra GPU idle time per dispatch on the spread-out run against the collapsed one."""
    timelines = {}
    for overlap in (0, 2):
        db = prof.profile([exe, "--launches", str(trace_launches)], overlap, mode="kernel")
        timelines[overlap] = prof.dispatch_timeline(db) if db else None
    spread, collapsed = timelines[0], timelines[2]
    if not (spread and collapsed):
        v.check(False, "no rocprofv3 trace, so the barrier overhead could not be measured")
        return
    v.record("barrier_overhead_source", "trace")
    for label, tl in (("spread", spread), ("collapsed", collapsed)):
        v.record(f"trace.{label}.busy_pct", tl["busy_pct"])
        v.record(f"trace.{label}.median_gap_us", tl["median_gap_us"])
        v.record(f"trace.{label}.idle_per_dispatch_us", tl["idle_per_dispatch_us"])
    v.record("barrier_overhead_us", round(spread["idle_per_dispatch_us"] - collapsed["idle_per_dispatch_us"], 3))


def run(args) -> None:
    """Ordering must hold at every point. What forced collapse is worth is a warning."""
    v = core.Verdict("barrier_cost", args.out)
    exe = core.binary("barrier_cost_sweep")
    argv = [exe, "--launches", str(args.launches)]
    swept = {mode: _sweep_one_mode(v, args, argv, mode) for mode in (2, 0)}
    spread, collapsed = swept[0][0], swept[2][0]
    barriers = {mode: count for mode, (_, count) in swept.items() if count is not None}
    if 2 in barriers and 0 in barriers and barriers[2] >= barriers[0]:
        v.warn(
            f"forcing collapse did not remove barrier packets ({barriers[2]} with min_overlap=2 vs "
            f"{barriers[0]} with 0), so the benefit figures compare two multi-stream runs"
        )
    finest = _record_growth(v, spread)
    _record_deltas(v, spread, collapsed)
    _check_benefit(v, args, spread, collapsed, finest)
    if not args.no_trace:
        _barrier_overhead(v, exe, args.trace_launches)
    v.finish()

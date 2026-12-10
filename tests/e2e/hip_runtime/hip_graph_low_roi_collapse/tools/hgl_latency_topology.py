# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Raw hipGraphLaunch latency, and the collapse decision per graph topology."""

from __future__ import annotations

import hgl_core as core
import hgl_profile as prof


def _fixed_cost(v: core.Verdict, args, on: dict, nodes: dict) -> None:
    """Fit launch time against node count over the empty shapes.

    The slope is per-node dispatch and the intercept is the fixed cost per launch. A
    ceiling on the whole graph cannot isolate the fixed cost, and dividing by node count
    hides it, so the fit keeps them apart.
    """
    empty = [(nodes[c], us) for c, us in on.items() if c.startswith("empty") and c in nodes]
    fit = core.line_fit(empty)
    if not v.check(
        fit is not None,
        f"need three empty shapes of differing size to separate fixed from per-node cost, got "
        f"{len({n for n, _ in empty})} distinct size(s) across {len(empty)} shape(s)",
    ):
        v.finish()
    assert fit is not None  # v.finish() exited above when the fit was missing
    overhead, per_node, r2 = fit
    v.record("fixed_overhead_us", round(overhead, 3))
    v.record("per_node_us", round(per_node, 3))
    v.record("fit_r2", round(r2, 6))
    # Below this r2 the cost is not fixed-plus-per-node on this machine, so the split is
    # meaningless and the ceiling is not applied to a number that cannot be trusted.
    if v.check(
        r2 >= args.min_fit,
        f"launch time is not linear in node count (r2={r2:.4f}, want >= {args.min_fit}), so fixed and "
        f"per-node cost cannot be separated from {sorted(empty)}",
    ):
        # Bounded on both sides: a negative intercept is not a cheap launch but a sign
        # the cost does not start at zero nodes the way the model assumes.
        v.check(
            0 <= overhead <= args.max_overhead_us,
            f"fixed cost per hipGraphLaunch of {overhead:.2f} us is outside 0 to {args.max_overhead_us:.0f} us; "
            f"a negative value means the fitted model does not describe this machine",
        )


def run_latency(args) -> None:
    """Collapse enabled only: with it off these shapes do not finish in reasonable time."""
    v = core.Verdict("launch_latency", args.out)
    argv = [core.binary("launch_latency"), "--launches", str(args.launches), "--warmup", str(args.warmup)]
    nodes: dict = {}
    on, runs = core.timed_runs(argv, 2, args.repeats, key="launch_steady_us", carry=("nodes", nodes))
    for case, us in sorted(on.items()):
        v.record(f"launch_us.{case}", round(us, 3))
        v.record(f"spread_pct.{case}", round(core.spread_pct([r[case] for r in runs if case in r]), 2))
    _fixed_cost(v, args, on, nodes)
    v.finish()


def _check_queues(v: core.Verdict, args, argv: list, shape: str, got: str) -> None:
    """Confirm the decision reached the hardware: collapsed graphs use fewer queues."""
    db = prof.profile(argv, 2, mode="kernel")
    spread = prof.queue_spread(db) if db else None
    if not spread:
        # Without the trace the queue check cannot run, and an unverified shape must not
        # report as passing.
        v.check(False, f"{shape}: no queue trace, so the queue placement could not be checked")
        return
    v.record(f"queues.{shape}", spread["queues"])
    if got == "collapse":
        v.check(
            spread["queues"] <= args.max_collapsed_queues,
            f"{shape}: collapsed but kernels landed on {spread['queues']} queues "
            f"(expected <= {args.max_collapsed_queues})",
        )
    else:
        # The other half of the heuristic: heavy work keeps its parallelism.
        v.check(
            spread["queues"] > 1,
            f"{shape}: kept multi-stream but kernels landed on a single queue, so the overlap was lost anyway",
        )


def _check_shape(v: core.Verdict, args, exe: str, shape: str) -> None:
    argv = [exe, "--shape", shape, "--launches", str(args.launches)]
    rc, results, err = core.run_checked(argv, 2, log=True)
    if rc != 0:
        v.check(False, f"{shape}: workload exited {rc}")
        return
    if not results:
        v.check(False, f"{shape}: no result emitted")
        return
    expect = results[0]["expect"]
    gates = core.gate_decisions(err)
    if expect == "no_decision":
        # A linear chain forms one segment, so the gate never runs.
        v.check(not gates, f"{shape}: expected no collapse decision, but the gate ran {len(gates)} time(s)")
        return
    if core.hit_depth_guard(err):
        # The depth guard short-circuits before the ROI gate.
        v.check(expect == "keep", f"{shape}: depth guard skipped collapse but the shape was expected to {expect}")
        v.record(f"verdict.{shape}", "depth_guard")
        return
    if not v.check(bool(gates), f"{shape}: the gate produced no verdict"):
        return
    got = gates[0]["verdict"]
    v.record(f"verdict.{shape}", got)
    v.record(f"slack.{shape}", gates[0]["slack"])
    v.record(f"sync_cost.{shape}", gates[0]["sync_cost"])
    v.check(
        got == expect,
        f"{shape}: gate said '{got}' but the shape should be '{expect}' "
        f"(work={gates[0]['work']} slack={gates[0]['slack']} sync_cost={gates[0]['sync_cost']})",
    )
    _check_queues(v, args, argv, shape, got)


def run_topology(args) -> None:
    """The gate's verdict must match the shape, and the queue spread must agree.

    One shape per process: the gate's log lines carry no shape name, so running several
    together would make them impossible to attribute.
    """
    v = core.Verdict("topology", args.out)
    exe = core.binary("topology_collapse")
    shapes = core.list_cases(exe)
    if not shapes:
        core.fail("topology_collapse --list returned nothing")
    for shape in shapes:
        _check_shape(v, args, exe, shape)
    v.finish()

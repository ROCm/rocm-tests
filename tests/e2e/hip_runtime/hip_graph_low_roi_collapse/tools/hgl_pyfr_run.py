# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PyFR 2D couette flow: collapse must cut barrier packets and raise the step rate."""

from __future__ import annotations

import hgl_core as core
import hgl_pyfr as pyfr


def _barrier_plans(v: core.Verdict, args, case: tuple) -> None:
    """Does collapse fire on the real PyFR graphs? Scheduling 0 collapses, 2 does not."""
    work, mesh, ini = case
    plans = {}
    for mode in (0, 2):
        err = pyfr.pyfr_log(args.venv, work, mesh, ini, mode, args.log_steps)
        core.require_gate_ran(err, f"SEGMENT_SCHEDULING={mode}")
        plans[mode] = core.sync_plan_totals(err)
        v.record(f"barriers.scheduling_{mode}", plans[mode]["barriers"])
        v.record(f"graphs.scheduling_{mode}", plans[mode]["graphs"])
    v.check(
        plans[0]["barriers"] < plans[2]["barriers"],
        f"collapse did not reduce barrier packets on the real PyFR graphs: "
        f"{plans[0]['barriers']} with it on vs {plans[2]['barriers']} with it off",
    )


def _step_rates(v: core.Verdict, args, case: tuple) -> dict:
    """Median steps per second for each scheduling mode."""
    work, mesh, ini = case
    rates = {}
    for mode in (0, 2):
        samples = [
            pyfr.steps_per_second(args.venv, work, mesh, ini, mode, tuple(args.steps)) for _ in range(args.repeats)
        ]
        good = [s for s in samples if s]
        if not good:
            core.fail(f"scheduling={mode}: no throughput measurement succeeded")
        rates[mode] = core.median_of(good)
        v.record(f"steps_per_s.scheduling_{mode}", round(rates[mode], 3))
        v.record(f"spread_pct.scheduling_{mode}", round(core.spread_pct(good), 2))
    return rates


def run(args) -> None:
    """Run under scheduling 0 (collapse on) and 2 (collapse off) and compare.

    Throughput is noisy, so the barrier count is the structural check and the step-rate
    ratio is a deliberately modest floor.
    """
    v = core.Verdict("pyfr", args.out)
    case = pyfr.prepare_case(args.venv, args.case_dir)
    _barrier_plans(v, args, case)
    rates = _step_rates(v, args, case)
    ratio = rates[0] / rates[2] if rates[2] else 0.0
    v.record("speedup", round(ratio, 3))
    v.check(
        ratio >= args.min_speedup,
        f"collapse gives only {ratio:.2f}x on PyFR (want >= {args.min_speedup:.2f}x); "
        f"{rates[0]:.2f} vs {rates[2]:.2f} steps/s",
    )
    v.finish()

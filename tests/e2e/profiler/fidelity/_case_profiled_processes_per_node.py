# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""N profiled processes on the node (measurement; whole node).

1, 2, 4 and 8 processes (one per GPU, as many as the node has) under --kernel-trace at the same time, each running
20,000 tiny kernels (opt_app many 20000). The node must have no other GPU processes (else INFRA_ERROR). The wall time of
each step is reported (contention in the profiler or the driver). Passes when every step ran: every process exited 0
and the step has a wall time; a process that failed or was killed at the limit is a new failure (opt_app's own HIP
failure is judged against an unprofiled rerun). No step possible (no GPU count) is INFRA_ERROR.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import (
    DRIVERS,
    exit_problem,
    measurement_verdict,
    opt_app_ok,
    run_problem,
    wait_idle,
)


def step_problems(n: int, gpus: list[str], r: dict) -> list:
    """Problems of one step (driver result {wall_s, rcs, outputs}): a profiled process that did not exit 0 (missing,
    non-zero, signal, killed at the limit) and a step without a wall time are findings."""
    rcs, outs = r.get("rcs") or {}, r.get("outputs") or {}
    probs = [
        exit_problem(
            f"n{n}_gpu{g}", rcs.get(g), profiled=True, text=str(outs.get(g) or ""), timed_out=rcs.get(g) == 124
        )
        for g in gpus[:n]
    ]
    probs.append(run_problem(f"n{n}", profiled=True, rc=0, value=r.get("wall_s")))
    return [x for x in probs if x]


def run(ctx: CaseContext) -> Verdict:
    others, state = wait_idle(ctx, 30)
    if others:
        return Verdict(INFRA_ERROR, reason=f"other GPU processes running (pids {others})", evidence={"idle": state})
    hw = ctx.hw()
    ng = int(hw.get("gpu_count") or 0)
    vis = [g for g in (ctx.facts().get("rocr_visible_devices") or "").split(",") if g]
    gpus = vis if vis else [str(i) for i in range(ng)]
    exe = ctx.binaries["opt_app"]
    driver = ctx.staged_path(DRIVERS, "fidelity_driver.py")
    ev, metrics, problems = {"idle_check": state}, {}, []
    steps = [n for n in (1, 2, 4, 8) if n <= min(ng, len(gpus))]
    if not steps:
        return Verdict(INFRA_ERROR, reason=f"no GPU to run on (gpu_count={ng}, visible={gpus})", evidence=ev)
    for n in steps:
        d = ctx.path(f"n{n}")
        cmd = [ctx.rocprofv3, "--kernel-trace", "-d", f"{d}/{{gpu}}", "-o", "run", "--", exe, "many", "20000"]
        _, r = ctx.node.python_script(
            driver,
            [
                "parallel",
                "--log-prefix",
                ctx.path(f"n{n}"),
                "--gpus",
                ",".join(gpus[:n]),
                "--timeout",
                "1200",
                "--",
                *cmd,
            ],
            timeout=1500,
            label=f"n{n}",
            cwd=ctx.work,
        )
        for g, out in (r.get("outputs") or {}).items():
            v = opt_app_ok(ctx, out, f"n{n}_{g}", ["many", "20000"])
            if v:
                return v
        rcs = r.get("rcs") or {}
        ctx.log(f"processes={n} wall_s={r.get('wall_s')} rcs={rcs}")
        ev[f"n{n}_s"], ev[f"n{n}_rcs"] = r.get("wall_s"), rcs
        problems += step_problems(n, gpus, r)
        if r.get("wall_s") is not None:
            metrics[f"profiled_processes_{n}_wall_s"] = float(r["wall_s"])
        ctx.rm(d)
    return measurement_verdict([x for x in problems if x], evidence={**ev, "kind": "measurement"}, metrics=metrics)

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Nested roctxProfilerResume/Pause with --selected-regions.

opt_app nest: resume; 10 k_in; resume; 10 k_in; pause; 10 k_in; pause; 10 k_out. Oracle: without
--selected-regions-ref-count the first pause stops collection (k_in = 20); with it the inner pair is ignored
(k_in = 30); k_out = 0 in both; both runs exit 0 and their kernel-trace files are readable.
"""

from __future__ import annotations

from tests.common.profiler.verdict import Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import by_pid, kernel_totals, opt_app_ok, read_problem, run_exit, with_problems

RUNS = {"plain": (["--selected-regions"], 20), "refcount": (["--selected-regions", "--selected-regions-ref-count"], 30)}


def judge(got: dict[str, tuple[int, int]]) -> list[Finding]:
    """got: {run: (k_in, k_out)} -> a finding per run whose window is not the documented one."""
    out = []
    for n, (_o, want) in RUNS.items():
        k_in, k_out = got.get(n, (0, 0))
        if (k_in, k_out) != (want, 0):
            out.append(Finding(n, "window", f"k_in={k_in} k_out={k_out}, expected k_in={want} k_out=0"))
    return out


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["opt_app"]
    got, problems = {}, []
    for name, (opts, _want) in RUNS.items():
        d = ctx.path(name)
        rr = ctx.run(
            [ctx.rocprofv3, "--kernel-trace", *opts, "-f", "csv", "-d", d, "-o", "run", "--", exe, "nest"],
            cwd=ctx.work,
            timeout=300,
            label=name,
        )
        v = opt_app_ok(ctx, rr.output, name, ["nest"])
        if v:
            return v
        problems.append(run_exit(rr, name))
        per, unread = by_pid(ctx, d, "k_in", "k_out")
        problems.append(read_problem(name, {"unreadable": unread}))
        t = kernel_totals(per)
        got[name] = (t.get("k_in", 0), t.get("k_out", 0))
        ctx.rm(d)
    ev = {f"{n}_k_in": got[n][0] for n in RUNS} | {f"{n}_k_out": got[n][1] for n in RUNS}
    ctx.log(str(ev))
    return with_problems(Verdict.from_findings(judge(got), evidence=ev), problems)

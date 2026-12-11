# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Nested roctxProfilerResume/Pause with --selected-regions.

opt_app nest: resume; 10 k_in; resume; 10 k_in; pause; 10 k_in; pause; 10 k_out. Oracle: without
--selected-regions-ref-count the first pause stops collection (k_in = 20); with it the inner pair is ignored
(k_in = 30); k_out = 0 in both.
"""

from __future__ import annotations

from tests.common.profiler.verdict import Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import by_pid, kernel_totals, opt_app_ok

RUNS = {"plain": (["--selected-regions"], 20), "refcount": (["--selected-regions", "--selected-regions-ref-count"], 30)}


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["opt_app"]
    got = {}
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
        t = kernel_totals(by_pid(ctx, d, "k_in", "k_out"))
        got[name] = (t.get("k_in", 0), t.get("k_out", 0))
        ctx.rm(d)
    ev = {f"{n}_k_in": got[n][0] for n in RUNS} | {f"{n}_k_out": got[n][1] for n in RUNS}
    ctx.log(str(ev))
    findings = [
        Finding(n, "window", f"k_in={got[n][0]} k_out={got[n][1]}, expected k_in={want} k_out=0")
        for n, (_o, want) in RUNS.items()
        if got[n] != (want, 0)
    ]
    return Verdict.from_findings(findings, evidence=ev)

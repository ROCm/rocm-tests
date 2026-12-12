# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Record loss at the highest dispatch rate: 500,000 tiny kernels from one thread under --kernel-trace (inline path)
and --sys-trace. Oracle: kernel records equal kernels launched."""

from __future__ import annotations

from tests.common.profiler.verdict import Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import by_pid, kernel_totals, opt_app_ok

N = 500000
MODES = {"kernel": "--kernel-trace", "sys": "--sys-trace"}


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["opt_app"]
    findings, ev = [], {}
    for m, opt in MODES.items():
        d = ctx.path(m)
        rr = ctx.run(
            [ctx.rocprofv3, opt, "-f", "csv", "-d", d, "-o", "run", "--", exe, "many", str(N)],
            cwd=ctx.work,
            timeout=900,
            label=m,
        )
        v = opt_app_ok(ctx, rr.output, m, ["many", str(N)])
        if v:
            return v
        k = kernel_totals(by_pid(ctx, d, "k_tiny")).get("k_tiny", 0)
        ctx.rm(d)
        ctx.log(f"mode={m} rc={rr.rc} k_tiny_records={k} launched={N}")
        ev[m] = f"{k}/{N}"
        if k != N:
            findings.append(Finding(m, "records_lost", f"{k} of {N} kernels recorded"))
    return Verdict.from_findings(findings, evidence=ev)

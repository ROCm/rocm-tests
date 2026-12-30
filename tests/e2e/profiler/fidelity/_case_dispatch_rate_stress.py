# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Record loss at the highest dispatch rate: 500,000 tiny kernels from one thread under --kernel-trace (inline path)
and --sys-trace. Oracle: kernel records equal kernels launched, every run exits 0 and its kernel-trace files are
readable. A run killed by SIGSEGV whose output names rocprofiler-sdk's signal pool release is the known signal-pool
crash, and so are the records it lost; any other crash or loss is new."""

from __future__ import annotations

from tests.common.profiler.verdict import Finding, Verdict
from tests.e2e.profiler._constants import SIGNAL_POOL_RELEASE
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import by_pid, kernel_totals, opt_app_ok, read_problem, run_exit, with_problems

N = 500000
MODES = {"kernel": "--kernel-trace", "sys": "--sys-trace"}


def judge(m: str, k: int, pool_crash: bool = False) -> list[Finding]:
    """A finding when the mode's kernel records are not the kernels launched (known when the run died in the signal
    pool's release)."""
    key = SIGNAL_POOL_RELEASE.key if pool_crash else None
    return [] if k == N else [Finding(m, "records_lost", f"{k} of {N} kernels recorded", key)]


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["opt_app"]
    findings, ev, problems = [], {}, []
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
        problems.append(run_exit(rr, m, known=(SIGNAL_POOL_RELEASE,)))
        per, unread = by_pid(ctx, d, "k_tiny")
        problems.append(read_problem(m, {"unreadable": unread}))
        k = kernel_totals(per).get("k_tiny", 0)
        ctx.rm(d)
        ctx.log(f"mode={m} rc={rr.rc} k_tiny_records={k} launched={N}")
        ev[m] = f"{k}/{N}"
        findings += judge(m, k, SIGNAL_POOL_RELEASE.matches(rr.rc, rr.output))
    v = with_problems(Verdict.from_findings(findings, evidence=ev), problems)
    return v.mark_checked(SIGNAL_POOL_RELEASE.key)

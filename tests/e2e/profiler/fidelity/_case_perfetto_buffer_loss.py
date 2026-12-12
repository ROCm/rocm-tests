# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Perfetto output that does not fit.

40,000 kernels with a 2 MB Perfetto buffer (default discard policy), with a 4 KB shared-memory hint, and with the
defaults; the CSV of the same run is the reference. Oracle per configuration: the CSV holds at least 40,000 kernels, and
every kernel reaches the Perfetto file or rocprofv3 reports the loss (a line in its output that names Perfetto with
drop, discard, lost, full or overflow). Needs a Perfetto trace processor (ROCM_TEST_PROFILER_TRACE_PROCESSOR or
trace_processor_shell on PATH): without one a TEST PLATFORM skip. The buffer and shared-memory caps are documented; the
missing report is the known defect (2 MB buffer and 4 KB hint).
"""

from __future__ import annotations

import re

from tests.common.profiler.verdict import UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import first_file, opt_app_ok, pftrace_kernels, records, trace_processor

N = 40000
CONFIGS = {
    "buffer_2mb": ["--perfetto-buffer-size", "2048"],
    "shmem_4kb": ["--perfetto-shmem-size-hint", "4"],
    "default": [],
}
KNOWN = "perfetto_silent_loss"
WARNED = re.compile(r"perfetto.*(drop|discard|lost|full|overflow)|(drop|discard|lost).*perfetto", re.I)


def judge(c: str, n_csv, n_pf, warned: int, rc: int) -> Finding | None:
    if not isinstance(n_csv, int) or n_csv < N:
        return Finding(c, "csv_reference", f"{n_csv} of {N} kernels in the CSV (rc {rc})")
    if n_pf == n_csv or warned > 0:
        return None
    return Finding(
        c,
        "silent_loss",
        f"{n_pf} of {n_csv} kernels in the Perfetto file, no loss report",
        KNOWN if c in ("buffer_2mb", "shmem_4kb") else None,
    )


def run(ctx: CaseContext) -> Verdict:
    if not trace_processor(ctx):
        return Verdict(
            UNSUPPORTED, reason="no Perfetto trace processor on the node (set ROCM_TEST_PROFILER_TRACE_PROCESSOR)"
        )
    exe = ctx.binaries["opt_app"]
    findings, ev = [], {}
    for c, opts in CONFIGS.items():
        d = ctx.path(c)
        rr = ctx.run(
            [
                ctx.rocprofv3,
                "--kernel-trace",
                "-f",
                "csv",
                "pftrace",
                *opts,
                "-d",
                d,
                "-o",
                "run",
                "--",
                exe,
                "many",
                str(N),
            ],
            cwd=ctx.work,
            timeout=600,
            label=c,
        )
        v = opt_app_ok(ctx, rr.output, c, ["many", str(N)])
        if v:
            return v
        n_csv = records(ctx, d).get("csv", {}).get("kernel")
        k = pftrace_kernels(ctx, first_file(ctx, d, ".pftrace"), "k_tiny%")
        n_pf, loss = k.get("count"), sum((k.get("data_loss") or {}).values())
        warned = sum(1 for line in (rr.output or "").splitlines() if WARNED.search(line))
        ctx.log(
            f"case={c} rc={rr.rc} csv_kernels={n_csv} pftrace_kernels={n_pf} perfetto_data_loss_stat={loss} "
            f"warnings={warned}"
        )
        ev[c] = f"{n_pf}/{n_csv}"
        f = judge(c, n_csv, n_pf, warned, rr.rc)
        findings += [f] if f else []
        ctx.rm(d)
    return Verdict.from_findings(findings, evidence=ev).mark_checked(KNOWN)

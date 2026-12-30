# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Perfetto output that does not fit.

40,000 kernels with a 2 MB Perfetto buffer (default discard policy), with a 4 KB shared-memory hint, and with the
defaults; the CSV of the same run is the reference. Oracle per configuration: the CSV holds at least 40,000 kernels, and
every kernel reaches the Perfetto file or rocprofv3 reports the loss (a line in its output that names Perfetto with
drop, discard, lost, full or overflow). Needs a Perfetto trace processor (the one the area provisions in
ROCM_TEST_PROFILER_TRACE_PROCESSOR, or trace_processor_shell on PATH): without one BLOCKED (a node tool). The buffer and
shared-memory caps are documented; the missing report is the known defect (2 MB buffer and 4 KB hint), tagged only on
its signature: a Perfetto file was written and holds some kernel slices, fewer than the CSV (no file, or a file with no
kernel slice, is new). Every run must exit 0 (a non-zero exit or a signal is a new failure, also when the records are
complete).
"""

from __future__ import annotations

import re

from tests.common.profiler.verdict import Finding, Verdict, missing_tool
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import (
    first_file,
    opt_app_ok,
    pftrace_kernels,
    read_problem,
    records,
    run_exit,
    trace_processor,
    with_problems,
)

N = 40000
CONFIGS = {
    "buffer_2mb": ["--perfetto-buffer-size", "2048"],
    "shmem_4kb": ["--perfetto-shmem-size-hint", "4"],
    "default": [],
}
KNOWN = "perfetto_silent_loss"
WARNED = re.compile(r"perfetto.*(drop|discard|lost|full|overflow)|(drop|discard|lost).*perfetto", re.I)


def judge(c: str, n_csv, n_pf, warned: int, rc: int, pf_file: bool = True) -> Finding | None:
    """The configuration's record finding; the known tag only with the defect's signature (a Perfetto file with
    0 < kernel slices < CSV kernels, no loss report, a configuration with a documented cap)."""
    if not isinstance(n_csv, int) or n_csv < N:
        return Finding(c, "csv_reference", f"{n_csv} of {N} kernels in the CSV (rc {rc})")
    if n_pf == n_csv or warned > 0:
        return None
    if not pf_file:
        return Finding(c, "no_perfetto_file", f"no .pftrace file written ({n_csv} kernels in the CSV), no loss report")
    sig = isinstance(n_pf, int) and 0 < n_pf < n_csv
    return Finding(
        c,
        "silent_loss",
        f"{n_pf} of {n_csv} kernels in the Perfetto file, no loss report",
        KNOWN if sig and c in ("buffer_2mb", "shmem_4kb") else None,
    )


def run(ctx: CaseContext) -> Verdict:
    if not trace_processor(ctx):
        return missing_tool(
            "the Perfetto trace processor", rock=False, detail="not provisioned (ROCM_TEST_PROFILER_TRACE_PROCESSOR)"
        )
    exe = ctx.binaries["opt_app"]
    findings, ev, problems = [], {}, []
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
        problems.append(run_exit(rr, c))
        rec = records(ctx, d)
        problems.append(read_problem(c, rec))
        n_csv = rec.get("csv", {}).get("kernel")
        pf = first_file(ctx, d, ".pftrace")
        k = pftrace_kernels(ctx, pf, "k_tiny%")
        n_pf, loss = k.get("count"), sum((k.get("data_loss") or {}).values())
        warned = sum(1 for line in (rr.output or "").splitlines() if WARNED.search(line))
        ctx.log(
            f"case={c} rc={rr.rc} csv_kernels={n_csv} pftrace_kernels={n_pf} perfetto_data_loss_stat={loss} "
            f"warnings={warned}"
        )
        ev[c] = f"{n_pf}/{n_csv}"
        f = judge(c, n_csv, n_pf, warned, rr.rc, bool(pf))
        findings += [f] if f else []
        ctx.rm(d)
    return with_problems(Verdict.from_findings(findings, evidence=ev).mark_checked(KNOWN), problems)

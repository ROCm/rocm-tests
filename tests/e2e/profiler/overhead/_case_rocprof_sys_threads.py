# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocprof-sys tracing cost against thread count.

api_overhead_bench launches 20,000 kernels from 1, 4 and 16 threads, without a profiler and under
``rocprof-sys-run --trace --rocm`` with rocpd output (ROCPROFSYS_USE_ROCPD=1; output in the work directory, 900 s
limit). Measurement: nanoseconds per launch for each thread count with and without rocprof-sys, reported as metrics.
Oracle: every rocprof-sys run exits 0 with its number and its rocpd output holds kernel records (a cost figure without
proof that rocprof-sys collected anything is not a measurement of its cost; ``judge``); an unprofiled run that fails is
INFRA_ERROR; otherwise the case passes with the numbers. The 16-thread rocprof-sys run killed by SIGSEGV with
rocprofiler-systems' own SIGSEGV error line is a known defect (``rocprof_sys_multithread_segv``); a failure of the 1- or
4-thread run, another signal, or no such line stays new.
"""

from __future__ import annotations

import os
import re

from tests.common.profiler.node_helper import exit_status
from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import exit_finding, records

THREADS = (1, 4, 16)
# rocprofiler-systems' failure handler: "### ERROR ### [rocprofiler-systems][PID=..][TID=..] signal=11 (SIGSEGV) ..."
MULTITHREAD_SEGV = exit_status.Signature(
    "rocprof_sys_multithread_segv", r"\[rocprofiler-systems\]\S* signal=11 \(SIGSEGV\)", frozenset({139})
)
LAUNCHES = "20000"


def ns_per_op(out: str) -> float | None:
    m = re.findall(r"ns_per_op=([0-9.]+)", out)
    return float(m[0]) if m else None


def run(ctx: CaseContext) -> Verdict:
    rs = os.path.join(os.path.dirname(ctx.rocprofv3), "rocprof-sys-run")
    if not ctx.sh(f"test -x {rs}").ok:
        return Verdict(INFRA_ERROR, reason="rocprof-sys-run not found in --rock-dir")
    bench = ctx.binaries["api_overhead_bench"]
    runs: list[dict] = []
    for t in THREADS:
        nr = ctx.run([bench, "launch", LAUNCHES, str(t)], cwd=ctx.work, timeout=900, label=f"none_t{t}")
        rr = ctx.run(
            [rs, "--trace", "--rocm", "--", bench, "launch", LAUNCHES, str(t)],
            cwd=ctx.work,
            timeout=900,
            env={"ROCPROFSYS_OUTPUT_PATH": ctx.path(f"rs{t}"), "ROCPROFSYS_USE_ROCPD": "1"},
            label=f"rocprof_sys_t{t}",
        )
        a, b = ns_per_op(nr.output), ns_per_op(rr.output)
        db = records(ctx, "counts", ctx.path(f"rs{t}")).get("rocpd") or {}
        k, unread = db.get("kernel"), db.get("unreadable") or 0
        ctx.log(f"threads={t} ns_per_launch none={a} (rc {nr.rc}) rocprof_sys={b} (rc {rr.rc}) kernel_records={k}")
        runs.append(
            {
                "threads": t,
                "none_rc": nr.rc,
                "none": a,
                "prof_rc": rr.rc,
                "rocprof_sys": b,
                "kernels": k,
                "unreadable": unread,
                "prof_text": rr.output or "",
            }
        )
        ctx.rm(ctx.path(f"rs{t}"))
    return judge(runs)


def judge(runs: list[dict]) -> Verdict:
    """runs: {"threads", "none_rc", "none" (ns per launch), "prof_rc", "rocprof_sys", "kernels" (rocpd kernel records),
    "unreadable" (databases that could not be read)} per thread count. An unprofiled run that fails or prints no number
    is INFRA_ERROR; a rocprof-sys run that exits non-zero, hangs, prints no number or leaves no readable kernel record
    is a FAIL (``run_failed``, ``hung``, ``no_result``, ``no_kernel_records``); otherwise PASS with the numbers
    (reported only)."""
    ev: dict = {}
    bad: list[Finding] = []
    for r in runs:
        t = r["threads"]
        ev[f"t{t}_none"], ev[f"t{t}_rocprof_sys"] = r["none"], r["rocprof_sys"]
        ctl = exit_status.judge_exit(r["none_rc"], profiled=False, where=f"none_t{t}")
        if ctl is not None or r["none"] is None:
            why = ctl.detail if ctl is not None else "no ns_per_op"
            return Verdict(INFRA_ERROR, reason=f"unprofiled run none_t{t} failed: {why}", evidence=ev)
        known = (MULTITHREAD_SEGV,) if t == 16 else ()
        f = exit_finding(r["prof_rc"], f"rocprof_sys_t{t}", text=r.get("prof_text", ""), known=known)
        if f:
            bad.append(f)
        elif r["rocprof_sys"] is None:
            bad.append(Finding(f"rocprof_sys_t{t}", "no_result", "rocprof-sys-run exited 0 without an ns_per_op line"))
        elif r.get("unreadable") or not r.get("kernels"):
            bad.append(
                Finding(
                    f"rocprof_sys_t{t}",
                    "no_kernel_records",
                    f"rocprof-sys-run exited 0 with kernels={r.get('kernels')} in its rocpd output "
                    f"(unreadable databases: {r.get('unreadable') or 0})",
                )
            )
        ev[f"t{t}_kernel_records"] = r.get("kernels")
    metrics = {
        f"{k}_ns_per_launch": float(v) for k, v in ev.items() if v is not None and not k.endswith("_kernel_records")
    }
    if bad:
        return Verdict(FAIL, findings=bad, evidence=ev, metrics=metrics)
    return Verdict(PASS, evidence=ev, metrics=metrics, reported=[f"measurement: {ev}"])

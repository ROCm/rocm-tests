# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Stopping a profiled run with a signal.

A long launch loop under rocprofv3 --kernel-trace gets SIGTERM, SIGINT or SIGKILL 3 s after it holds the GPU. Oracle:
every run exits within 60 s of the signal; after SIGTERM and SIGINT the trace up to the signal is written (kernel
records > 0); after SIGKILL no trace is expected (reported).
"""

from __future__ import annotations

from tests.common.profiler.verdict import Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, no_result, opt_app_verdict


def judge(res: dict) -> Verdict:
    v = opt_app_verdict(res.get("opt_app"))
    if v:
        return v
    sigs = res.get("signals", {})
    ev = {f"{s}_kernels": (sigs.get(s) or {}).get("kernels") for s in ("TERM", "INT", "KILL")}
    bad = []
    for s in ("TERM", "INT", "KILL"):
        r = sigs.get(s) or {}
        if r.get("hung"):
            bad.append(Finding(s, "no_exit", f"SIG{s}: no exit within 60 s"))
        if s != "KILL" and not r.get("kernels"):
            bad.append(Finding(s, "no_trace", f"SIG{s}: no kernel records written (rc {r.get('rc')})"))
    return Verdict.from_findings(bad, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    res, tail = drive(ctx, "signal_stop.py", {"bin": ctx.binaries["opt_app"]}, timeout=900)
    if res is None:
        return no_result("signal_stop.py", tail)
    return judge(res)

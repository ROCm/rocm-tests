# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Stopping a profiled run with a signal.

A long launch loop under rocprofv3 --kernel-trace gets SIGTERM, SIGINT or SIGKILL 3 s after it holds the GPU. Oracle:
every run exits within 60 s of the signal with the signal's status or 0 (143 or 0 after SIGTERM, 130 or 0 after SIGINT,
137 after SIGKILL); any other status (a SIGSEGV or SIGABRT in rocprofv3's signal path, 139/134) is a finding even when
records were flushed. After SIGTERM and SIGINT the trace up to the signal is written (kernel records > 0, every trace
file readable); after SIGKILL no trace is expected (reported).
"""

from __future__ import annotations

from tests.common.profiler.verdict import Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, no_result, opt_app_verdict, run_exits

EXPECTED_RC = {"TERM": (0, 143), "INT": (0, 130), "KILL": (137,)}


def judge(res: dict) -> Verdict:
    v = opt_app_verdict(res.get("opt_app"))
    if v:
        return v
    sigs = res.get("signals", {})
    ev = {f"{s}_kernels": (sigs.get(s) or {}).get("kernels") for s in ("TERM", "INT", "KILL")}
    ev.update({f"{s}_rc": (sigs.get(s) or {}).get("rc") for s in ("TERM", "INT", "KILL")})
    bad, reported = [], []
    for s in ("TERM", "INT", "KILL"):
        r = sigs.get(s) or {}
        if r.get("hung"):
            bad.append(Finding(s, "no_exit", f"SIG{s}: no exit within 60 s"))
        elif "rc" in r:
            exits, _ = run_exits(
                [{"rc": r["rc"], "profiled": True, "where": s, "text": r.get("tail", ""), "expected": EXPECTED_RC[s]}]
            )
            bad += exits
        unreadable = int(r.get("unreadable") or 0)
        if s == "KILL":
            if unreadable:
                reported.append(f"SIGKILL: {unreadable} trace files cut off (expected after SIGKILL)")
            continue
        if unreadable:
            bad.append(Finding(s, "trace_unreadable", f"SIG{s}: {unreadable} trace files could not be read"))
        elif not r.get("kernels"):
            bad.append(Finding(s, "no_trace", f"SIG{s}: no kernel records written (rc {r.get('rc')})"))
    return Verdict.from_findings(bad, reported=reported, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    res, tail = drive(ctx, "signal_stop.py", {"bin": ctx.binaries["opt_app"]}, timeout=900)
    if res is None:
        return no_result("signal_stop.py", tail)
    return judge(res)

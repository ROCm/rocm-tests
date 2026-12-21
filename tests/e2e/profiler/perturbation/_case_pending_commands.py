# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""More than 256 pending commands per queue.

s07_pending queues 20,000 kernels before synchronizing, under --sys-trace, --kernel-trace --hip-runtime-trace, and the
forced queue-replacement path (--kernel-trace with ROCPROFILER_QUEUE_INTERPOSITION=0). Oracle: exit 0 (the shared
exit-status rule) and every kernel recorded in readable trace files in each mode. A SIGSEGV whose output names
rocprofiler-sdk's signal pool release is the known signal-pool crash, and so are the kernels it did not record.
"""

from __future__ import annotations

from tests.common.profiler.verdict import Finding, Verdict
from tests.e2e.profiler._constants import SIGNAL_POOL_RELEASE
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, no_result, run_exits

N = 20000


def judge(res: dict) -> Verdict:
    ev, bad = {}, []
    for m in ("sys", "hip_runtime", "legacy"):
        r = res.get(m) or {}
        ev[m] = f"rc{r.get('rc')}:k{r.get('kernels')}"
        text = r.get("tail", "")
        bad += run_exits(
            [{"rc": r.get("rc"), "profiled": True, "where": m, "text": text, "known": (SIGNAL_POOL_RELEASE,)}]
        )[0]
        key = SIGNAL_POOL_RELEASE.key if SIGNAL_POOL_RELEASE.matches(r.get("rc"), text) else None
        if r.get("unreadable"):
            bad.append(Finding(m, "trace_unreadable", f"{r['unreadable']} trace files could not be read", key))
        elif int(r.get("kernels") or 0) < N:
            bad.append(Finding(m, "incomplete", f"rc {r.get('rc')}, {r.get('kernels')} of {N} kernels recorded", key))
    return Verdict.from_findings(bad, evidence=ev).mark_checked(SIGNAL_POOL_RELEASE.key)


def run(ctx: CaseContext) -> Verdict:
    res, tail = drive(ctx, "pending_commands.py", {"bin": ctx.binaries["s07_pending"]}, timeout=1200)
    if res is None:
        return no_result("pending_commands.py", tail)
    return judge(res)

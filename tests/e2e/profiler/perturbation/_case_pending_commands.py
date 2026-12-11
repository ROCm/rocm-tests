# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""More than 256 pending commands per queue.

s07_pending queues 20,000 kernels before synchronizing, under --sys-trace, --kernel-trace --hip-runtime-trace, and the
forced queue-replacement path (--kernel-trace with ROCPROFILER_QUEUE_INTERPOSITION=0). Oracle: exit 0 and every kernel
recorded in each mode.
"""

from __future__ import annotations

from tests.common.profiler.verdict import Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, no_result

N = 20000


def judge(res: dict) -> Verdict:
    ev, bad = {}, []
    for m in ("sys", "hip_runtime", "legacy"):
        r = res.get(m) or {}
        ev[m] = f"rc{r.get('rc')}:k{r.get('kernels')}"
        if not (r.get("rc") == 0 and int(r.get("kernels") or 0) >= N):
            bad.append(Finding(m, "incomplete", f"rc {r.get('rc')}, {r.get('kernels')} of {N} kernels recorded"))
    return Verdict.from_findings(bad, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    res, tail = drive(ctx, "pending_commands.py", {"bin": ctx.binaries["s07_pending"]}, timeout=1200)
    if res is None:
        return no_result("pending_commands.py", tail)
    return judge(res)

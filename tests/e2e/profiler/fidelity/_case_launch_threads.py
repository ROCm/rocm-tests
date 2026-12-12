# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Per-launch cost against submitting threads (measurement).

api_overhead_bench launch 20000 with 1, 4, 16, 32 and 64 threads, without a profiler and under --kernel-trace; ns per
launch of each configuration is reported as a metric. Passes when every run exited 0 with its BENCH number; an
unprofiled run without one is INFRA_ERROR, a profiled run without one (crash, abort, no number) a new failure.
"""

from __future__ import annotations

import re

from tests.common.profiler.verdict import Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import measurement_verdict, run_problem

THREADS = (1, 4, 16, 32, 64)
NS = re.compile(r"ns_per_op=([0-9.]+)")


def ns(output: str) -> float | None:
    m = NS.search(output or "")
    return float(m.group(1)) if m else None


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["api_overhead_bench"]
    ev, metrics, problems = {}, {}, []
    for t in THREADS:
        app = [exe, "launch", "20000", str(t)]
        ra = ctx.run(app, cwd=ctx.work, timeout=600, label=f"t{t}_none")
        a = ns(ra.output)
        d = ctx.path(f"t{t}")
        rb = ctx.run(
            [ctx.rocprofv3, "--kernel-trace", "-d", d, "-o", "run", "--", *app],
            cwd=ctx.work,
            timeout=600,
            label=f"t{t}_kt",
        )
        b = ns(rb.output)
        problems += [
            run_problem(f"t{t}_none", profiled=False, rc=ra.rc, value=a),
            run_problem(f"t{t}_kernel_trace", profiled=True, rc=rb.rc, value=b),
        ]
        ctx.rm(d)
        ctx.log(f"threads={t} ns_per_launch none={a} (rc {ra.rc}) kernel_trace={b} (rc {rb.rc})")
        ev[f"t{t}_none"], ev[f"t{t}_kt"] = a, b
        for k, v in ((f"launch_ns_t{t}_none", a), (f"launch_ns_t{t}_kernel_trace", b)):
            if v is not None:
                metrics[k] = v
    return measurement_verdict([x for x in problems if x], evidence={**ev, "kind": "measurement"}, metrics=metrics)

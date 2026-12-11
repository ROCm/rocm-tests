# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocprof-sys tracing cost against thread count.

api_overhead_bench launches 20,000 kernels from 1, 4 and 16 threads, without a profiler and under
``rocprof-sys-run --trace --rocm`` (output in the work directory, 900 s limit). Measurement: nanoseconds per launch for
each thread count with and without rocprof-sys, reported as metrics; the case passes with the numbers.
"""

from __future__ import annotations

import os
import re

from tests.common.profiler.verdict import INFRA_ERROR, PASS, Verdict
from tests.e2e.profiler._context import CaseContext

THREADS = (1, 4, 16)
LAUNCHES = "20000"


def ns_per_op(out: str) -> float | None:
    m = re.findall(r"ns_per_op=([0-9.]+)", out)
    return float(m[0]) if m else None


def run(ctx: CaseContext) -> Verdict:
    rs = os.path.join(os.path.dirname(ctx.rocprofv3), "rocprof-sys-run")
    if not ctx.sh(f"test -x {rs}").ok:
        return Verdict(INFRA_ERROR, reason="rocprof-sys-run not found in --rock-dir")
    bench = ctx.binaries["api_overhead_bench"]
    ev: dict = {}
    for t in THREADS:
        a = ns_per_op(
            ctx.run([bench, "launch", LAUNCHES, str(t)], cwd=ctx.work, timeout=900, label=f"none_t{t}").output
        )
        rr = ctx.run(
            [rs, "--trace", "--rocm", "--", bench, "launch", LAUNCHES, str(t)],
            cwd=ctx.work,
            timeout=900,
            env={"ROCPROFSYS_OUTPUT_PATH": ctx.path(f"rs{t}")},
            label=f"rocprof_sys_t{t}",
        )
        b = ns_per_op(rr.output)
        ctx.log(f"threads={t} ns_per_launch none={a} rocprof_sys={b}")
        ev[f"t{t}_none"], ev[f"t{t}_rocprof_sys"] = a, b
        ctx.rm(ctx.path(f"rs{t}"))
    metrics = {f"{k}_ns_per_launch": float(v) for k, v in ev.items() if v is not None}
    return Verdict(PASS, evidence=ev, metrics=metrics, reported=[f"measurement: {ev}"])

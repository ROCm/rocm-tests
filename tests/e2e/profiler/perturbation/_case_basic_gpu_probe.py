# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Basic GPU work on every GPU before any profiling: device properties, memory info, device and host allocations with
memset (hip_mem_probe), also with DEBUG_CLR_AQL_DEV_QUEUE=0. The case takes every GPU of the node. Oracle: every call
returns hipSuccess and the program exits 0 in both runs.
"""

from __future__ import annotations

from tests.common.profiler.verdict import Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, no_result


def judge(res: dict) -> Verdict:
    bad = [
        Finding(
            e,
            "gpu_calls_failed",
            f"rc {(res.get(e) or {}).get('rc')}, {(res.get(e) or {}).get('errors')} " f"calls without success",
        )
        for e in ("default", "devq0")
        if not ((res.get(e) or {}).get("rc") == 0 and (res.get(e) or {}).get("errors") == 0)
    ]
    return Verdict.from_findings(
        bad, evidence={"gpus": res.get("visible"), **{e: res.get(e) for e in ("default", "devq0")}}
    )


def run(ctx: CaseContext) -> Verdict:
    res, tail = drive(ctx, "basic_gpu_probe.py", {"bin": ctx.binaries["hip_mem_probe"]}, timeout=900)
    if res is None:
        return no_result("basic_gpu_probe.py", tail)
    return judge(res)

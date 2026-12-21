# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Basic GPU work with no profiler in the process: device properties, memory info, device and host allocations with
memset (hip_mem_probe, on device 0 of the GPUs it is given), also with DEBUG_CLR_AQL_DEV_QUEUE=0. Judged at session
level: the area runs the probe once per session before its first profiler case with programs (``_session_probe``, on the
first GPU that case was given), so the verdict does not depend on pytest's order; a failing session probe also makes
every later case INFRA_ERROR. The case also runs the probe now (the state the earlier cases left). Oracle: in the
session probe and in this run, every call returns hipSuccess and the program exits 0 in both runs.
"""

from __future__ import annotations

from tests.common.profiler.verdict import Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, no_result


def judge(res: dict, session: dict | None = None) -> Verdict:
    bad = []
    for where, r in (("session_start", session), ("now", res)):
        if r is None:
            continue
        for e in ("default", "devq0"):
            if not ((r.get(e) or {}).get("rc") == 0 and (r.get(e) or {}).get("errors") == 0):
                bad.append(
                    Finding(
                        f"{where}:{e}",
                        "gpu_calls_failed",
                        f"rc {(r.get(e) or {}).get('rc')}, {(r.get(e) or {}).get('errors')} calls without success",
                    )
                )
    ev = {"gpus": res.get("visible"), **{e: res.get(e) for e in ("default", "devq0")}}
    if session is not None:
        ev["session_probe"] = session
    return Verdict.from_findings(bad, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    res, tail = drive(ctx, "basic_gpu_probe.py", {"bin": ctx.binaries["hip_mem_probe"]}, timeout=900)
    if res is None:
        return no_result("basic_gpu_probe.py", tail)
    return judge(res, ctx.session_probe or None)

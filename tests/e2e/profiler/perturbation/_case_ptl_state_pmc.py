# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Peak-throughput limiter (PTL) state around counter collection.

KFD lets a profiler disable PTL; the driver exposes the state in sysfs (<device>/ptl/ptl_enable, ptl_format) only when
the GPU firmware supports PTL. The state is read before, during and after a --pmc run, then around a rocprof-sys
device-counter session (needs root or passwordless sudo; skipped otherwise). Oracle: the state after each profiler
equals the state before it, and each profiled run exits 0; the state during the runs is reported. Not applicable when
the GPU has no PTL sysfs. The PTL state is per device: no other process may hold the GPU under test (INFRA_ERROR
otherwise).
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._counters import need_counters
from tests.e2e.profiler.perturbation._util import drive, gpus, no_result, run_exits


def judge(res: dict) -> Verdict:
    if res.get("idle_wait_left"):
        return Verdict(INFRA_ERROR, reason=f"other processes on the GPU under test (pids {res['idle_wait_left']})")
    if res.get("no_ptl"):
        return Verdict(
            UNSUPPORTED,
            reason=f"no PTL sysfs (the GPU firmware does not support PTL): {res.get('path')}, amdgpu ptl="
            f"{res.get('amdgpu_ptl')!r}",
        )
    keys = ("before", "pmc_during", "pmc_after", "pmc_rc", "devcnt_before", "devcnt_during", "devcnt_after")
    ev = {k: res.get(k) for k in keys if k in res}
    ev.update({k: res[k] for k in ("devcnt_rc",) if k in res})
    bad, _ = run_exits(
        [
            {"rc": res[k], "profiled": True, "where": k[:-3], "text": res.get(f"{k[:-3]}_tail", "")}
            for k in ("pmc_rc", "devcnt_rc")
            if k in res
        ]
    )
    if res.get("pmc_after") != res.get("before"):
        bad.append(Finding("pmc", "pmc_not_restored", f"{res.get('before')} -> {res.get('pmc_after')}"))
    if "devcnt_after" in res and res["devcnt_after"] != res.get("devcnt_before"):
        bad.append(
            Finding(
                "device_counting", "device_counting_not_restored", f"{res['devcnt_before']} -> {res['devcnt_after']}"
            )
        )
    return Verdict.from_findings(bad, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    v = need_counters(ctx, "SQ_WAVES")
    if v:
        return v
    res, tail = drive(ctx, "ptl_state_pmc.py", {"bin": ctx.binaries["pmc_fixed"], "gpu": gpus(ctx)[0]}, timeout=1800)
    if res is None:
        return no_result("ptl_state_pmc.py", tail)
    return judge(res)

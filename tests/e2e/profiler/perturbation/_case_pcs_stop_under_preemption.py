# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Stopping PC sampling while queues are preempted (heavy).

A neighbour pair oversubscribes the GPU's hardware queues (opt_app conc twice with GPU_MAX_HW_QUEUES=64); a PC-sampled
process is stopped with SIGTERM at a random point, ROCM_TEST_PROFILER_REPEATS times (default 20). Oracle: no hang (exit
within 60 s), every profiled run exits 0 or with SIGTERM's status 143 (a crash in the signal path is a finding), and
no new GPU fault lines in the kernel log (not checked when the log is not readable). A neighbour that fails (other than
0 or 143) is INFRA_ERROR. The case needs the hardware queues oversubscribed: when KFD sysfs shows the queue count at
the signal never above the GPU's hardware queues (num_cp_queues), a run without findings is INCONCLUSIVE.
"""

from __future__ import annotations

import os

from tests.common.profiler.verdict import INCONCLUSIVE, PASS, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, gpus, need_feature, no_result, opt_app_verdict, run_exits


def judge(res: dict) -> Verdict:
    v = opt_app_verdict(res.get("opt_app"))
    if v:
        return v
    faults = res.get("faults")
    ev = {
        "runs": res.get("runs"),
        "hangs": res.get("hangs"),
        "new_fault_lines": "not_checked (kernel log not readable)" if faults is None else faults,
    }
    runs = []
    for e in res.get("exits") or ():
        if not e.get("hung"):
            runs.append(
                {
                    "rc": e.get("rc"),
                    "profiled": True,
                    "where": f"r{e.get('run')}",
                    "text": e.get("tail", ""),
                    "expected": (0, 143),
                }
            )
        for i, rc in enumerate(e.get("neighbour_rc") or (), 1):
            runs.append({"rc": rc, "profiled": False, "where": f"n{i}_{e.get('run')}", "expected": (0, 143)})
    exits, infra = run_exits(runs)
    if infra:
        return infra
    bad = list(exits)
    if res.get("hangs"):
        bad.append(Finding("pcs", "no_exit_after_sigterm", f"{res['hangs']} of {res.get('runs')} runs"))
    if faults:
        bad.append(Finding("kernel_log", "new_gpu_fault_lines", f"{faults} lines"))
    load = [x for x in res.get("load") or () if x.get("queues") is not None and x.get("hqds")]
    over = sum(1 for x in load if x["queues"] > x["hqds"])
    ev["oversubscribed_runs"] = f"{over} of {len(load)}" if load else "not_checked (KFD sysfs not readable)"
    if load:
        ev["max_queues"] = max(x["queues"] for x in load)
        ev["hqds"] = load[0]["hqds"]
    if bad:
        return Verdict.from_findings(bad, evidence=ev)
    if load and not over:
        return Verdict(
            INCONCLUSIVE,
            reason=f"hardware queues never oversubscribed at the signal (max {ev['max_queues']} queues, "
            f"{ev['hqds']} HQDs)",
            evidence=ev,
        )
    return Verdict(PASS, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    v = need_feature(ctx, "pcs_host_trap")
    if v:
        return v
    n = repeats(20)
    spec = {
        "bin": ctx.binaries["opt_app"],
        "gpu": gpus(ctx)[0],
        "runs": n,
        "seed": os.environ.get("ROCM_TEST_PROFILER_SEED"),
    }
    res, tail = drive(ctx, "pcs_stop_under_preemption.py", spec, timeout=max(3600, 180 * n))
    if res is None:
        return no_result("pcs_stop_under_preemption.py", tail)
    return judge(res)

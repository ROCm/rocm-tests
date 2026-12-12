# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Stopping PC sampling while queues are preempted (heavy).

A neighbour pair oversubscribes the GPU's hardware queues (opt_app conc twice with GPU_MAX_HW_QUEUES=64); a PC-sampled
process is stopped with SIGTERM at a random point, ROCM_TEST_PROFILER_REPEATS times (default 20). Oracle: no hang (exit
within 60 s) and no new GPU fault lines in the kernel log (not checked when the log is not readable).
"""

from __future__ import annotations

import os

from tests.common.profiler.verdict import PASS, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, gpus, need_feature, no_result, opt_app_verdict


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
    bad = []
    if res.get("hangs"):
        bad.append(Finding("pcs", "no_exit_after_sigterm", f"{res['hangs']} of {res.get('runs')} runs"))
    if faults:
        bad.append(Finding("kernel_log", "new_gpu_fault_lines", f"{faults} lines"))
    return Verdict.from_findings(bad, evidence=ev) if bad else Verdict(PASS, evidence=ev)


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

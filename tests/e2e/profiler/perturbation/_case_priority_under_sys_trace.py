# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Queue-priority preemption under --sys-trace, with an external test program.

The program (not part of this repository; its source file is named by ROCM_TEST_PROFILER_PRIORITY_TEST_SRC on the test
node) checks that high-priority work preempts normal-priority work and prints `CWSR_VERDICT: <PASS|FAIL|SKIP_*> ...
prio_ratio=<x>`. It runs without a profiler and under --sys-trace, with DEBUG_HIP_IGNORE_STREAM_PRIORITY=0 (HIP ignores
stream priority otherwise). Oracle: its verdict is the same with the profiler as without (PASS both): high-priority work
still preempts. --sys-trace uses the queue-replacement path; a FAIL there with rocprofv3's generic queue-replacement
warning is the known loss of queue properties. Needs root or passwordless sudo (the program reads KFD debugfs).
"""

from __future__ import annotations

import os

from tests.common.profiler.command import join
from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import BLOCKED, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import checked, drive, no_result

SRC_ENV = "ROCM_TEST_PROFILER_PRIORITY_TEST_SRC"


def judge(res: dict) -> Verdict:
    if res.get("build_rc"):
        return Verdict(
            INFRA_ERROR, reason=f"the priority test program did not build: {res.get('build_tail', '')[-500:]}"
        )
    a, b = res.get("bare") or {}, res.get("sys") or {}
    ev = {
        "bare": a.get("verdict"),
        "prio_ratio_bare": a.get("ratio"),
        "sys_trace": b.get("verdict"),
        "prio_ratio_sys": b.get("ratio"),
        "queue_replacement_warnings": res.get("warnings"),
    }
    if (a.get("verdict") or "").startswith("SKIP_"):
        return Verdict(UNSUPPORTED, reason=f"the priority test does not apply here: {a['verdict']} ({a.get('reason')})")
    if a.get("verdict") != "PASS":
        return Verdict(INFRA_ERROR, reason="the priority test does not pass without a profiler", evidence=ev)
    if b.get("verdict") == "PASS":
        return Verdict(PASS, evidence=ev)
    if (res.get("warnings") or 0) > 0:
        return Verdict.from_findings(
            [
                Finding(
                    "sys",
                    "priority_lost_or_test_failed_under_sys_trace",
                    f"verdict {b.get('verdict')!r}, ratio " f"{b.get('ratio')}",
                    "queue_replacement_queue_properties",
                )
            ],
            evidence=ev,
        )
    return Verdict.from_findings(
        [
            Finding(
                "sys", "test_fails_under_sys_trace_without_a_queue_replacement_warning", f"verdict {b.get('verdict')!r}"
            )
        ],
        evidence=ev,
    )


def run(ctx: CaseContext) -> Verdict:
    src = os.environ.get(SRC_ENV, "")
    if not src:
        return Verdict(
            BLOCKED,
            reason=f"the external priority test program is not available (set {SRC_ENV} to its "
            "source file on the test node)",
        )
    if not ctx.sh(f"test -f {join([src])}").ok:
        return Verdict(BLOCKED, reason=f"{SRC_ENV}={src} is not a file on the test node")
    require_root_or_sudo(ctx.facts(), "the priority test program reads KFD debugfs")
    res, tail = drive(ctx, "priority_under_sys_trace.py", {"src": src, "arch": ctx.hw().get("gfx", "")}, timeout=2400)
    if res is None:
        return no_result("priority_under_sys_trace.py", tail)
    return checked(judge(res), "queue_replacement_queue_properties")

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A process started attach-ready (ROCP_TOOL_ATTACH=1), nobody attached, running an all-reduce over every GPU of the
node, up to 8 (at least 4; rccl-tests all_reduce_perf from the ROCm install). 10 runs; GPU memory faults counted from
the output. Oracle: 0 faults (control: 5 runs without ROCP_TOOL_ATTACH, which must have none, else INFRA_ERROR).
"""

from __future__ import annotations

from tests.common.profiler.command import join
from tests.common.profiler.verdict import BLOCKED, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, gpus, no_result


def judge(res: dict, ng: int) -> Verdict:
    ev = {"gpus": ng, "faults_attach_ready": f"{res.get('ready')}/10", "faults_plain": f"{res.get('plain')}/5"}
    if res.get("plain"):
        return Verdict(INFRA_ERROR, reason="faults without attach-ready", evidence=ev)
    if not res.get("ready"):
        return Verdict(PASS, evidence=ev)
    return Verdict.from_findings(
        [Finding("attach_ready", "memory_access_faults", f"{res['ready']} of 10 attach-ready runs")], evidence=ev
    )


def run(ctx: CaseContext) -> Verdict:
    arp = f"{ctx.node.rock_dir}/bin/all_reduce_perf"
    if not ctx.sh(f"test -x {join([arp])}").ok:
        return Verdict(
            BLOCKED, reason="rccl-tests all_reduce_perf is not in this ROCm install (a tests package has it)"
        )
    g = gpus(ctx)
    if len(g) < 4:
        return Verdict(UNSUPPORTED, reason=f"needs 4 GPUs (gpus={len(g)})")
    ng = min(len(g), 8)
    res, tail = drive(ctx, "attach_ready_collectives.py", {"arp": arp, "ngpus": ng}, timeout=3600)
    if res is None:
        return no_result("attach_ready_collectives.py", tail)
    return judge(res, ng)

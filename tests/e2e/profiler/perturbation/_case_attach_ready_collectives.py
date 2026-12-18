# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A process started attach-ready (ROCP_TOOL_ATTACH=1), nobody attached, running an all-reduce over every GPU of the
node, up to 8 (at least 4; rccl-tests all_reduce_perf from the ROCm install). ROCM_TEST_PROFILER_REPEATS (default 40)
attach-ready runs and a quarter as many plain runs (at least 10), interleaved; GPU memory faults counted from the
output. 40 runs see at least one fault with about 95% probability at a fault rate of 7% per run (10 runs: about 52%).
Oracle: 0 faults and every attach-ready run exits 0 (a run that aborts or times out without the fault words is a finding
too); a plain run that faults or fails means the node or workload is broken (INFRA_ERROR).
"""

from __future__ import annotations

from tests.common.profiler.command import join
from tests.common.profiler.verdict import INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, gpus, no_result, run_exits


def judge(res: dict, ng: int) -> Verdict:
    nr = int(res.get("ready_runs") or len(res.get("ready_rc") or ()) or 10)
    np_ = int(res.get("plain_runs") or len(res.get("plain_rc") or ()) or 5)
    ev = {"gpus": ng, "faults_attach_ready": f"{res.get('ready')}/{nr}", "faults_plain": f"{res.get('plain')}/{np_}"}
    if res.get("plain"):
        return Verdict(INFRA_ERROR, reason="faults without attach-ready", evidence=ev)
    tails = res.get("tails") or {}
    exits, infra = run_exits(
        [
            *(
                {"rc": rc, "profiled": False, "where": f"plain{i}", "text": tails.get(f"plain{i}", "")}
                for i, rc in enumerate(res.get("plain_rc") or (), 1)
            ),
            *(
                {"rc": rc, "profiled": True, "where": f"ready{i}", "text": tails.get(f"ready{i}", "")}
                for i, rc in enumerate(res.get("ready_rc") or (), 1)
            ),
        ]
    )
    if infra:
        return Verdict(INFRA_ERROR, reason=infra.reason, evidence=ev)
    f = list(exits)
    if res.get("ready"):
        f.insert(0, Finding("attach_ready", "memory_access_faults", f"{res['ready']} of {nr} attach-ready runs"))
    if not f:
        return Verdict(PASS, evidence=ev)
    return Verdict.from_findings(f, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    arp = f"{ctx.node.rock_dir}/bin/all_reduce_perf"
    if not ctx.sh(f"test -x {join([arp])}").ok:
        return Verdict(
            UNSUPPORTED, reason="rccl-tests all_reduce_perf is in a -tests build of ROCm only, not in this one"
        )
    g = gpus(ctx)
    if len(g) < 4:
        return Verdict(UNSUPPORTED, reason=f"needs 4 GPUs (gpus={len(g)})")
    ng = min(len(g), 8)
    nr = repeats(40)
    np_ = max(10, nr // 4)
    spec = {"arp": arp, "ngpus": ng, "ready_runs": nr, "plain_runs": np_}
    res, tail = drive(ctx, "attach_ready_collectives.py", spec, timeout=max(3600, 330 * (nr + np_)))
    if res is None:
        return no_result("attach_ready_collectives.py", tail)
    return judge(res, ng)

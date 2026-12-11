# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""HIP graph with kernel, memcpy, memset and event-record nodes, replayed 100 times with the kernel node's argument
updated between replays.

Runs: no profiler, --kernel-trace, --kernel-trace --memory-copy-trace, --sys-trace (CSV). Oracle: every run exits 0;
under each profiler every replay's kernel is recorded (100 k_node records); with copy tracing every memcpy node is
recorded (at least 100 copy records plus HIP shader-copy kernels, which is how HIP runs device-to-device graph
copies). The program's own result line (CHECK) is logged.
"""

from __future__ import annotations

import re

from tests.common.profiler.verdict import Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import by_pid, kernel_totals, records

MODES = {
    "none": None,
    "kernel": ["--kernel-trace"],
    "copy": ["--kernel-trace", "--memory-copy-trace"],
    "sys": ["--sys-trace"],
}
REPLAYS = 100


def judge(m: str, rc: int, k: int, copies: int) -> list[str]:
    bad = [f"{m}:rc{rc}"] if rc != 0 else []
    if m != "none" and k != REPLAYS:
        bad.append(f"{m}:kernels={k}")
    if m == "copy" and copies < REPLAYS:
        bad.append(f"copy:copies={copies}")
    return bad


def run(ctx: CaseContext) -> Verdict:
    app = [ctx.binaries["graph_nodes"], str(REPLAYS)]
    findings, ev = [], {}
    for m, opts in MODES.items():
        d = ctx.path(m)
        argv = app if opts is None else [ctx.rocprofv3, *opts, "-f", "csv", "-d", d, "-o", "run", "--", *app]
        rr = ctx.run(argv, cwd=ctx.work, timeout=300, label=m)
        chk = re.search(r"^CHECK.*$", rr.output or "", re.M)
        t = kernel_totals(by_pid(ctx, d, "k_node", "copyBuffer")) if opts else {}
        k, sk = t.get("k_node", 0), t.get("copyBuffer", 0)
        c = int(records(ctx, d).get("csv", {}).get("copy", 0)) + sk if opts else sk
        ctx.log(f"mode={m} rc={rr.rc} {chk.group(0) if chk else ''} k_node_records={k} copy_records={c}")
        ev[f"{m}_k"] = k
        findings += [Finding(m, "graph_records", b) for b in judge(m, rr.rc, k, c)]
        ctx.rm(d)
    return Verdict.from_findings(findings, evidence=ev)

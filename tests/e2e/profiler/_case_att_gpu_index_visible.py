# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""--att-gpu-index with ROCR_VISIBLE_DEVICES.

Both are set outside the application and both count the node's GPUs in KFD node order, while HIP renumbers the visible
GPUs from 0 in list order. att_dev runs the 18-dispatch thread-trace program on a chosen HIP device (per-dispatch
thread trace: 6 outputs expected on the traced GPU). Cases (V = the node's last GPU; W another GPU, not 1):
  ROCR_VISIBLE_DEVICES=V, kernels on HIP device 0: --att-gpu-index V traces them, --att-gpu-index 0 traces nothing;
  ROCR_VISIBLE_DEVICES=V,W, kernels on HIP device 1 (node GPU W): --att-gpu-index W traces them, V (visible, idle) and 1
  (the HIP device number) trace nothing.
Oracle: the node-order index of the GPU that ran traces all 6 dispatches and every other index traces nothing. The case
holds every GPU of the node and sets ROCR_VISIBLE_DEVICES itself: the numbering is what it checks.
"""

from __future__ import annotations

import re

from tests.common.profiler.command import join
from tests.common.profiler.hw_profile import supports
from tests.common.profiler.verdict import UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext

NOISE = re.compile(r"simple_timer|Opened result|HSA version|queue-intercept")
MSG = re.compile(r"warn|error|invalid|gpu.?index", re.I)


def plan(ngpu: int) -> list[tuple[str, str, int, int, int]]:
    """(case, ROCR_VISIBLE_DEVICES, HIP device, --att-gpu-index, expect traced)."""
    v = ngpu - 1
    w = v - 1
    if w == 1 and ngpu > 2:
        w = 0
    out = [
        ("single", str(v), 0, v, 1),
        ("single", str(v), 0, 0, 0),
        ("pair", f"{v},{w}", 1, w, 1),
        ("pair", f"{v},{w}", 1, v, 0),
    ]
    if w != 1 and v != 1:
        out.append(("pair", f"{v},{w}", 1, 1, 0))
    return out


def run(ctx: CaseContext) -> Verdict:
    hw = ctx.hw()
    if not supports("att", hw):
        return Verdict(UNSUPPORTED, reason=f"thread trace not supported on {hw.get('gfx') or 'this GPU'}")
    ngpu = int(hw.get("gpu_count") or 1)
    if ngpu < 2:
        return Verdict(UNSUPPORTED, reason=f"needs at least 2 GPUs (node has {ngpu})")
    exe = ctx.binaries["att_dev"]
    findings, ev = [], {"node_gpus": ngpu}
    for case, rvd, dev, idx, expect in plan(ngpu):
        d = ctx.path(f"{case}_idx{idx}")
        rr = ctx.run(
            [
                ctx.rocprofv3,
                "--att",
                "--att-gpu-index",
                str(idx),
                "--output-format",
                "csv",
                "-d",
                d,
                "-o",
                "run",
                "--",
                exe,
                "2432",
                "2000",
                "1",
                str(dev),
            ],
            cwd=ctx.work,
            timeout=600,
            env={"ROCR_VISIBLE_DEVICES": rvd},
            label=f"{case}_idx{idx}",
        )
        r = ctx.tool("att_check.py", "sel", d, "1 2 4 5 8 12")
        ids = r.split("ids=", 1)[-1].split(" ")[0]
        got = r.rsplit("match=", 1)[-1] == "1"
        msgs = sum(1 for x in rr.output.splitlines() if not NOISE.search(x) and MSG.search(x))
        running = next((x for x in rr.output.splitlines() if x.startswith("running on")), "")
        ctx.log(
            f"ROCR_VISIBLE_DEVICES={rvd} HIP device {dev} --att-gpu-index {idx}: rc={rr.rc} {running} traced=[{ids}] "
            f"messages={msgs}"
        )
        ev[f"{case}_idx{idx}"] = ids
        if rr.rc != 0 or not re.search(r"^DONE", rr.output, re.M):
            findings.append(Finding(f"{case}_idx{idx}", f"rc{rr.rc}", f"rc {rr.rc}, DONE missing or run failed"))
        if expect and not got:
            findings.append(Finding(f"{case}_idx{idx}", "not_traced", f"index {idx} traced [{ids}], want 1 2 4 5 8 12"))
        if not expect and ids != "-":
            findings.append(
                Finding(f"{case}_idx{idx}", f"traced_{ids}", f"index {idx} (not the GPU that ran) traced [{ids}]")
            )
        ctx.sh(f"find {join([d])} -name '*.att' -delete")
    return Verdict.from_findings(findings, evidence=ev)

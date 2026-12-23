# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Consecutive-kernel thread trace on a multi-GPU node.

att_mgpu runs one CPU thread and one HIP stream per GPU, released together, each launching 18 dispatches of six
GPU-filling kernels; GPU 0 skips its beta_kernel launches. Each run: rocprofv3 --att --att-shader-engine-mask
<SE 0 of each XCC> --kernel-trace --output-format csv --kernel-include-regex beta --kernel-iteration-range [1-4]
--att-consecutive-kernels 3 --att-gpu-index 0 -- att_mgpu 2432 500 1 1. The same command without
--att-consecutive-kernels runs first as the control. Known to time out GPU 0's queue preemption now and then, after
which the driver resets every GPU of the node: the case holds the whole node, is risky, and after a reset waits until
every GPU logged its reset as done and runs kernels again (up to 20 min), then stops. Oracle: ROCM_TEST_PROFILER_REPEATS
runs (default 40) exit 0 with DONE and add no queue-preemption timeout or GPU reset to the kernel log. A failed run
is the known defect only with such a kernel-log line; a crash or a missing DONE without one is new.
"""

from __future__ import annotations

import re
import time

from tests.common.profiler.hw_profile import se_mask, shell_rc, supports
from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.risky import require_risky_allowed
from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext

RESET = re.compile(
    r"qcm fence wait loop timeout|unsuccessful queues preemption|Failed to evict process queues|"
    r"GPU reset begin|VRAM is lost|MODE1 reset"
)
HEALED = re.compile(r"GPU reset\([0-9]+\) succeeded|GPU reset .*failed")
CLEAN = "rc=0 done=1 sigbus=0 reset_lines=0"


def summary(rc: int, log: str, kernel_lines: list[str]) -> str:
    resets = [x for x in kernel_lines if RESET.search(x)]
    return (
        f"rc={rc} done={len(re.findall(r'^DONE', log, re.M))} sigbus={len(re.findall(r'SIGBUS|Bus error', log))} "
        f"reset_lines={len(resets)}"
    )


def judge(outcomes: list[str]) -> list[Finding]:
    """Findings of the consecutive-kernel runs (one summary() each, in order). A failed run is the known defect only
    when the kernel log gained a queue-preemption timeout or GPU reset line during it; a failure without one (a
    rocprofv3 crash, a missing DONE) is new."""
    with_reset = [f"run {i}: {x}" for i, x in enumerate(outcomes, 1) if x != CLEAN and not x.endswith("reset_lines=0")]
    without = [f"run {i}: {x}" for i, x in enumerate(outcomes, 1) if x != CLEAN and x.endswith("reset_lines=0")]
    out = []
    if with_reset:
        out.append(Finding("consecutive_kernels", "resets_the_node", with_reset[0], "att_consecutive_reset"))
    if without:
        out.append(
            Finding(
                "consecutive_kernels",
                "crashes_without_reset",
                f"in {len(without)} of {len(outcomes)} runs, no preemption timeout or reset in the kernel log; "
                f"first: {without[0]}",
            )
        )
    return out


def run(ctx: CaseContext) -> Verdict:
    require_risky_allowed(ctx.case.id, "can reset every GPU of the node")
    hw = ctx.hw()
    if not supports("att", hw):
        return Verdict(UNSUPPORTED, reason=f"thread trace not supported on {hw.get('gfx') or 'this GPU'}")
    require_root_or_sudo(ctx.facts(), "the kernel log")
    ngpu = int(hw.get("gpu_count") or 1)
    if ngpu < 2:
        return Verdict(UNSUPPORTED, reason=f"needs at least 2 GPUs (node has {ngpu})")
    if not ctx.node.klog()["readable"]:
        return Verdict(INFRA_ERROR, reason="kernel log not readable")
    exe = ctx.binaries["att_mgpu"]
    att = [
        ctx.rocprofv3,
        "--att",
        "--att-shader-engine-mask",
        se_mask("first-per-xcc", hw),
        "--kernel-trace",
        "--output-format",
        "csv",
        "--kernel-include-regex",
        "beta",
        "--kernel-iteration-range",
        "[1-4]",
    ]

    def one(name: str, extra: list[str]) -> tuple[str, float, list[str]]:
        mark = ctx.node.klog()["mark"]
        d = ctx.path(name)
        rr = ctx.run(
            [*att, *extra, "--att-gpu-index", "0", "-d", d, "-o", "run", "--", exe, "2432", "500", "1", "1"],
            cwd=ctx.work,
            timeout=600,
            rm=[d],
            label=name,
        )
        lines = [x for x in ctx.node.klog(since=mark).get("lines", []) if RESET.search(x)]
        return summary(shell_rc(rr.rc), rr.output, lines), mark, lines

    def heal(mark: float) -> str:
        for i in range(1, 121):
            lines = ctx.node.klog(since=mark).get("lines", [])
            if (
                sum(1 for x in lines if HEALED.search(x)) >= ngpu
                and ctx.run([exe, "2432", "500", "1", "0"], cwd=ctx.work, timeout=60, label="heal").rc == 0
            ):
                return str(i * 10)
            time.sleep(10)
        return "never"

    c, _, _ = one("control", [])
    ctx.log(f"control (per-dispatch thread trace): {c}")
    if c != CLEAN:
        return Verdict(INFRA_ERROR, reason=f"per-dispatch thread trace fails: control [{c}]")
    outcomes: list[str] = []
    for r in range(1, repeats(40) + 1):
        x, mark, lines = one(f"r{r}", ["--att-consecutive-kernels", "3"])
        outcomes.append(x)
        ctx.log(f"run {r}: {x}")
        if x != CLEAN and not x.endswith("reset_lines=0"):
            ctx.log("kernel: " + " | ".join(lines[:6]))
            ctx.log(f"node reset in run {r}; every GPU reset and ran kernels again after {heal(mark)} s")
            break
    ev = {
        "gpus": ngpu,
        "runs": len(outcomes),
        "failed_runs": sum(x != CLEAN for x in outcomes),
        "node_resets": sum(not x.endswith("reset_lines=0") for x in outcomes),
    }
    return Verdict.from_findings(judge(outcomes), evidence=ev).mark_checked("att_consecutive_reset")

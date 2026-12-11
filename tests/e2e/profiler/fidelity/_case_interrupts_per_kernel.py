# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""GPU interrupts per kernel by source (measurement; needs root or passwordless sudo and bpftrace).

The amdgpu_iv tracepoint is counted per (client, source) with bpftrace for 25 s around 20,000 tiny kernels (opt_app
many 20000) without a profiler, under --kernel-trace, --sys-trace and --pmc SQ_WAVES. The end-of-pipe interrupt
(client 20, source 181) is the one tracing adds; interrupts per kernel are reported for it. Passes when every mode was
measured. The tracepoint counts every GPU and process of the node: INCONCLUSIVE when another GPU process was present
before or after a mode.
"""

from __future__ import annotations

from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import INCONCLUSIVE, INFRA_ERROR, UNSUPPORTED, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import DRIVERS, opt_app_ok, wait_idle

N = 20000
EOP = "20,181"
MODES = {"none": None, "kernel": ["--kernel-trace"], "sys": ["--sys-trace"], "pmc": ["--pmc", "SQ_WAVES"]}


def top(counts: dict[str, int], n: int = 4) -> str:
    return " ".join(f"c{k.replace(',', '/s')}:{v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:n])


def run(ctx: CaseContext) -> Verdict:
    require_root_or_sudo(ctx.facts(), "bpftrace on the amdgpu_iv tracepoint")
    if not ctx.sh("command -v bpftrace").ok:
        return Verdict(UNSUPPORTED, reason="bpftrace is not installed on the node")
    exe = ctx.binaries["opt_app"]
    driver = ctx.staged_path(DRIVERS, "fidelity_driver.py")
    dirty, ev, metrics = [], {}, {}
    for m, opts in MODES.items():
        d = ctx.path(f"t_{m}")
        app = [exe, "many", str(N)]
        cmd = app if opts is None else [ctx.rocprofv3, *opts, "-d", d, "-o", "run", "--", *app]
        o, state = wait_idle(ctx, 10)
        ev["idle_check"] = state
        if o:
            dirty.append(f"{m}_before:{o}")
            ctx.log(f"mode={m}: other GPU processes before: {o}")
        _, r = ctx.node.python_script(
            driver,
            ["iv", "--seconds", "25", "--log", ctx.path(f"{m}.log"), "--", *cmd],
            timeout=300,
            label=m,
            cwd=ctx.work,
        )
        if not r.get("ready"):
            return Verdict(INFRA_ERROR, reason=f"bpftrace did not attach: {r.get('why')}")
        o, _ = wait_idle(ctx, 5)
        if o:
            dirty.append(f"{m}_after:{o}")
            ctx.log(f"mode={m}: other GPU processes after: {o}")
        v = opt_app_ok(ctx, r.get("output", ""), m, None if opts is None else ["many", str(N)])
        if v:
            return v
        counts = r.get("counts") or {}
        eop = int(counts.get(EOP, 0))
        per = round(eop / N, 2)
        ctx.log(f"mode={m} end_of_pipe={eop} per_kernel={per:.2f} top=[{top(counts)}]")
        ev[f"eop_per_kernel_{m}"], metrics[f"interrupts_eop_per_kernel_{m}"] = per, per
        ctx.rm(d)
    if dirty:
        return Verdict(
            INCONCLUSIVE,
            reason=f"node-wide interrupt counts include other GPU processes ({';'.join(dirty)})",
            evidence=ev,
            metrics=metrics,
        )
    return Verdict.from_findings([], evidence={**ev, "kind": "measurement"}, metrics=metrics)

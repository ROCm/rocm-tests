# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""GPU interrupts per kernel by source (measurement; needs root or passwordless sudo and bpftrace).

The amdgpu_iv tracepoint is counted per (client, source) with bpftrace for 25 s around 20,000 tiny kernels (opt_app
many 20000) without a profiler, under --kernel-trace, --sys-trace and --pmc SQ_WAVES. The end-of-pipe interrupt
(client 20, source 181) is the one tracing adds; interrupts per kernel are reported for it. A mode is measured when its
command exited 0 and ended inside the bpftrace window (the driver returns the command's run time and the window) and,
for a profiled mode, at least one end-of-pipe interrupt was counted. Passes when every mode was measured. A mode that
outlasted the window, or a profiled mode with no end-of-pipe interrupt, is not measured: INCONCLUSIVE with the reason.
The unprofiled run failing is INFRA_ERROR; a profiled run that exits non-zero or by a signal is a new failure. The
tracepoint counts every GPU and process of the node: INCONCLUSIVE when another GPU process was present before or after
a mode.
"""

from __future__ import annotations

from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import INCONCLUSIVE, INFRA_ERROR, Verdict, missing_tool
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import DRIVERS, driver_exit, opt_app_ok, wait_idle, with_problems

N = 20000
EOP = "20,181"
MODES = {"none": None, "kernel": ["--kernel-trace"], "sys": ["--sys-trace"], "pmc": ["--pmc", "SQ_WAVES"]}
WINDOW_S = 25
WINDOW_MARGIN_S = 1.0  # bpftrace's window starts when it prints READY, slightly before the command starts


def top(counts: dict[str, int], n: int = 4) -> str:
    return " ".join(f"c{k.replace(',', '/s')}:{v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])[:n])


def not_measured(m: str, r: dict, profiled: bool) -> str:
    """'' or why one mode's count is not a measurement: the command ended after the bpftrace window, or (profiled)
    no end-of-pipe interrupt was counted."""
    end, win = r.get("cmd_end_s"), r.get("window_s")
    if end is None or win is None:
        return f"{m}: the driver gave no command time or window"
    if float(end) + WINDOW_MARGIN_S > float(win):
        return f"{m}: the command ran {float(end):.1f} s, longer than the {win} s bpftrace window"
    if profiled and int((r.get("counts") or {}).get(EOP, 0)) <= 0:
        return f"{m}: no end-of-pipe interrupt counted"
    return ""


def run(ctx: CaseContext) -> Verdict:
    require_root_or_sudo(ctx.facts(), "bpftrace on the amdgpu_iv tracepoint")
    if not ctx.sh("command -v bpftrace").ok:
        return missing_tool("bpftrace", rock=False, detail="not installed on the node")
    exe = ctx.binaries["opt_app"]
    driver = ctx.staged_path(DRIVERS, "fidelity_driver.py")
    dirty, ev, metrics, problems, unmeasured = [], {}, {}, [], []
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
            ["iv", "--seconds", str(WINDOW_S), "--log", ctx.path(f"{m}.log"), "--", *cmd],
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
        ex = driver_exit(r, m, profiled=opts is not None)
        problems.append(ex)
        counts = r.get("counts") or {}
        eop = int(counts.get(EOP, 0))
        per = round(eop / N, 2)
        why = not_measured(m, r, opts is not None)
        ctx.log(
            f"mode={m} rc={r.get('rc')} cmd_s={r.get('cmd_end_s')} window_s={r.get('window_s')} end_of_pipe={eop} "
            f"per_kernel={per:.2f} top=[{top(counts)}]{' not measured: ' + why if why else ''}"
        )
        ev[f"cmd_s_{m}"] = r.get("cmd_end_s")
        if ex is None and why:
            unmeasured.append(why)
        elif ex is None:
            ev[f"eop_per_kernel_{m}"], metrics[f"interrupts_eop_per_kernel_{m}"] = per, per
        ctx.rm(d)
    ev["window_s"] = WINDOW_S
    if unmeasured:
        v = Verdict(INCONCLUSIVE, reason="not measured: " + "; ".join(unmeasured), evidence=ev, metrics=metrics)
        return with_problems(v, problems)
    if dirty:
        v = Verdict(
            INCONCLUSIVE,
            reason=f"node-wide interrupt counts include other GPU processes ({';'.join(dirty)})",
            evidence=ev,
            metrics=metrics,
        )
        return with_problems(v, problems)
    return with_problems(Verdict.from_findings([], evidence={**ev, "kind": "measurement"}, metrics=metrics), problems)

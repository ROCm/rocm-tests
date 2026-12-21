# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Known-bad control for the torch.profiler HIP-graph completeness check.

In a ROCm 7.2.0 PyTorch environment, whose HIP-graph replay path loses torch.profiler kernel records (fixed later in
the HIP runtime), the graph completeness check must report the loss. It runs the check's sessions (graph replay at 4
to 2,048 nodes in several processes against the expected kernel counts, and a 20 ms stop-delay control) through the
run wrapper with a stall limit (no output for 300 s, at most 1,800 s; thread stacks recorded before the kill). Oracle:
the check (``_graph_check.graph_check``, the same code the PyTorch sub-area's graph replay case judges with) fails in
this environment, by lost records, missing sessions, a failed process or a hang, which proves it detects the defect;
this case fails when the check passes. TEST PLATFORM skip outside a ROCm 7.2.0 environment (the ROCm under test,
--rock-dir, first, then /opt/rocm). Not validated on hardware: no current environment has a ROCm 7.2.0 PyTorch.
"""

from __future__ import annotations

from tests.common.profiler.command import join
from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Finding, Verdict, missing_tool
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._graph_check import graph_check
from tests.e2e.profiler.fidelity._torch import torch_preconditions
from tests.e2e.profiler.fidelity._util import DRIVERS

STALL_S = 300.0
LIMIT_S = 1800.0


def rocm_version(ctx: CaseContext) -> str:
    """The version of the ROCm build under test (its own .info/version, never another install's); '' without it."""
    r = ctx.sh(f"cat {join([f'{ctx.node.rock_dir}/.info/version'])}")
    return r.stdout.strip().splitlines()[0] if r.ok and r.stdout.strip() else ""


def run(ctx: CaseContext) -> Verdict:
    v = torch_preconditions(ctx)
    if v:
        return v
    ver = rocm_version(ctx)
    if not ver:
        return missing_tool(".info/version", rock=True, detail=f"no {ctx.node.rock_dir}/.info/version")
    if not ver.startswith("7.2.0"):
        return Verdict(UNSUPPORTED, reason=f"needs a ROCm 7.2.0 PyTorch environment (ROCm {ver or 'unknown'})")
    # 5 big processes; the processes share a budget below the run's limit, so the sessions end before it
    sessions = [ctx.torch_python, ctx.staged_path(DRIVERS, "graph_profile_sessions.py"), "5", str(int(LIMIT_S - 120))]
    rr = ctx.run(sessions, cwd=ctx.work, timeout=LIMIT_S, stall=STALL_S, stacks_on_timeout=True, label="graph_check")
    ctx.claim_stall(rr)
    ev = {"rocm": ver}
    if rr.stalled:
        files = [r.get("file") for r in rr.stacks if not r.get("note")]
        ev.update(graph_check="hang", stacks=files or [r.get("note") for r in rr.stacks])
        ctx.log(f"rocm={ver} graph check hung ({rr.stalled}); stacks: {ev['stacks']}")
        return Verdict.from_findings([], evidence={**ev, "note": "the check fails by a hang in graph replay"})
    if rr.timed_out:
        return Verdict(INFRA_ERROR, reason=f"the graph check did not finish within {LIMIT_S:.0f} s", evidence=ev)
    status, gev = graph_check(rr.output)
    ev.update(gev)
    ctx.log(f"rocm={ver} graph check: {status} {gev}")
    if status == "FAIL":
        return Verdict.from_findings([], evidence={**ev, "note": "the check detects the known loss"})
    if status == "PASS":
        return Verdict.from_findings([Finding("", "check_passes_on_a_known_bad_build", str(gev))], evidence=ev)
    return Verdict(
        INFRA_ERROR, reason="the graph check gave no usable result (no TORCH_GRAPH or GRAPH_RUN lines)", evidence=ev
    )

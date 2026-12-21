# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Large dense solvers with counters on every rank (heavy, every GPU up to 8).

solver_big (rocSOLVER LU factor and solve at n = 100,000 or what fits in 60% of each GPU's memory bank, then the
symmetric eigensolver at 20,000; both scaled down on GPUs smaller than 228 CUs), one process per GPU. Unprofiled, then
every process under rocprofv3 --kernel-trace --pmc SQ_WAVES GRBM_GUI_ACTIVE (one counter group per run), each limited to
4x the unprofiled time + 10 min. The unprofiled run must exit 0 and solve correctly (info 0, relative residual below
1e-10; else INFRA_ERROR). Oracle: every profiled process exits 0, solves with info 0 and a relative residual below
1e-10, and its readable trace has dispatches. Dispatches without counter rows are reported (an open question, not
judged). The slowdown under counters is reported only.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, fnum, gpus, kv, no_result, run_exits


def scaled(value: int, floor: int, power: float, cus: int) -> int:
    s = min(1.0, max(0.05, cus / 228)) if cus else 1.0
    return max(floor, int(value * s**power))


def lu_order(mem_bytes: int, cus: int) -> int:
    """100,000 (scaled) unless two n x n double matrices exceed 60% of the memory: n = sqrt(0.6 * mem / 16),
    rounded down to thousands."""
    cap = scaled(100000, 2000, 0.3333, cus)
    x = int((0.6 * mem_bytes / 16) ** 0.5 / 1000) * 1000 if mem_bytes > 0 else cap
    return min(x, cap)


def solved(line: str) -> str:
    """'' when a SOLVER line reports info 0,0 and a relative residual below 1e-10, else what is wrong."""
    s = kv(line)
    if not line:
        return "no SOLVER line"
    if s.get("info") != "0,0":
        return f"info {s.get('info')}"
    resid = fnum(s.get("resid"))
    if resid is None or not resid < 1e-10:
        return f"relative residual {s.get('resid')}"
    return ""


def judge(res: dict, meta: dict) -> Verdict:
    rc0 = (res.get("none") or {}).get("rcs", {})
    if any(v != 0 for v in rc0.values()) or not rc0:
        return Verdict(INFRA_ERROR, reason=f"unprofiled run failed (exit codes {rc0})")
    wrong0 = {g: solved(r.get("none", "")) for g, r in (res.get("gpus") or {}).items() if "none" in r}
    wrong0 = {g: x for g, x in wrong0.items() if x}
    if wrong0:
        return Verdict(INFRA_ERROR, reason=f"unprofiled solve wrong: {wrong0}")
    w0, w1 = res["none"]["wall_s"], (res.get("pmc") or {}).get("wall_s")
    ev = {**meta, "unprofiled_wall_s": w0, "counters_wall_s": w1, "slowdown": f"{w1 / w0:.2f}x" if w0 and w1 else None}
    bad, unf = [], []
    pmc = res.get("pmc") or {}
    for g, r in (res.get("gpus") or {}).items():
        rc = pmc.get("rcs", {}).get(g)
        ex, _ = run_exits([{"rc": rc, "profiled": True, "where": f"g{g}", "text": (pmc.get("tails") or {}).get(g, "")}])
        if ex:
            bad += ex
            continue
        s1 = kv(r.get("pmc"))
        if not r.get("pmc"):
            bad.append(Finding(f"g{g}", "no_result", "no SOLVER line"))
            continue
        if s1.get("info") != "0,0":
            bad.append(Finding(f"g{g}", "info", f"info {s1.get('info')}"))
        resid = fnum(s1.get("resid"))
        if resid is None or not resid < 1e-10:
            bad.append(Finding(f"g{g}", "resid", f"relative residual {s1.get('resid')}"))
        if r.get("unreadable"):
            bad.append(Finding(f"g{g}", "trace_unreadable", f"{r['unreadable']} trace files could not be read"))
            continue
        d, c = int(r.get("dispatches") or 0), int(r.get("covered") or 0)
        if d <= 0:
            bad.append(Finding(f"g{g}", "no_dispatches_in_the_trace", "kernel trace empty"))
            continue
        if d != c:
            unf.append(f"g{g}: counters cover {c} of {d} dispatches")
    reported = [f"dispatches without counter rows (not judged): {'; '.join(unf)}"] if unf else []
    if bad:
        return Verdict.from_findings(bad, reported=reported, evidence=ev)
    return Verdict(PASS, reported=reported, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    missing = ctx.missing_optional("solver_big")
    if missing is not None:
        return missing
    prog = ctx.optional_program("solver_big")
    g = gpus(ctx)[:8]
    hw = ctx.hw()
    cus = int(hw.get("cu_count") or 0)
    mems = [int(x) for x in (ctx.tool("profile_tools.py", "device_mem", i) for i in g) if x.strip().isdigit()]
    mem = min(mems) if mems else 0
    if hw.get("apu") and hw.get("gfx") == "gfx942":  # MI300A: the processes share the host's memory
        kb = ctx.sh("awk '/^MemTotal/{print $2}' /proc/meminfo").stdout.strip()
        share = int(kb) * 1024 // len(g) if kb.isdigit() else 0
        mem = min(mem, share) if mem > 0 else share
    n_lu, n_eig = lu_order(mem, cus), scaled(20000, 2000, 0.3333, cus)
    spec = {"bin": prog, "gpus": g, "n_lu": n_lu, "n_eig": n_eig}
    res, tail = drive(ctx, "large_solver_counters.py", spec, timeout=14400)
    if res is None:
        return no_result("large_solver_counters.py", tail)
    return judge(res, {"ranks": len(g), "n_lu": n_lu, "n_eig": n_eig})

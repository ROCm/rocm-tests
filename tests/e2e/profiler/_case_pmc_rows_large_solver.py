# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Counter rows of a large rocSOLVER job on one GPU.

solver_big: LU factor and solve at ROCM_TEST_PROFILER_SOLVER_N (default 61,000, less when two n x n double matrices
exceed 60% of the GPU's memory, scaled down on GPUs with fewer than 228 CUs), then the symmetric eigensolver at
ROCM_TEST_PROFILER_EIG_N (20,000, scaled the same way), ROCM_TEST_PROFILER_REPEATS times (default 3) under rocprofv3
--kernel-trace --pmc SQ_WAVES GRBM_GUI_ACTIVE with CSV output. Oracle: every run exits 0 with a correct solver result
(info 0,0, relative residual below 1e-10) and a kernel trace with dispatches. Dispatches without both counter rows are
reported (reported, not judged), not judged.
"""

from __future__ import annotations

import math
import os
import re

from tests.common.profiler.command import join
from tests.common.profiler.verdict import BLOCKED, Finding, Verdict
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._counters import need_counters


def work_scale(cu_count: int) -> float:
    """CUs / 228 (the smallest validated Instinct part), clamped to 0.05..1."""
    return min(1.0, max(0.05, cu_count / 228)) if cu_count else 1.0


def scaled(n: int, floor: int, power: float, scale: float) -> int:
    return max(floor, int(n * scale**power))


def lu_size(mem: int, scale: float) -> int:
    c = scaled(61000, 2000, 0.3333, scale)
    x = int(math.sqrt(0.6 * mem / 16) / 1000) * 1000 if mem > 0 else c
    return min(x, c)


def field(text: str, key: str) -> str:
    m = re.search(rf"(?:^| ){key}=([^ ]*)", " " + text)
    return m.group(1) if m else ""


def run_checks(r: int, rc: int, solver: str, rows: str) -> tuple[list[str], str]:
    """(failures, unfiled report) of one run."""
    if rc != 0 or not solver:
        return [f"run{r}_exit_{rc}"], ""
    bad = []
    if field(solver, "info") != "0,0":
        bad.append(f"run{r}_info_{field(solver, 'info')}")
    try:  # as awk reads it: an absent value is 0
        ok = float(field(solver, "resid") or "0") < 1e-10
    except ValueError:
        ok = False
    if not ok:
        bad.append(f"run{r}_resid_{field(solver, 'resid')}")
    disp = field(rows, "dispatches")
    if disp.isdigit() and int(disp) > 0:
        miss = field(rows, "missing")
        return bad, ("" if miss == "0" else f"run{r}_rows_missing_{miss}_of_{disp}")
    return [*bad, f"run{r}_no_dispatches_in_the_trace"], ""


def run(ctx: CaseContext) -> Verdict:
    v = need_counters(ctx, "GRBM_GUI_ACTIVE", "SQ_WAVES")
    if v:
        return v
    exe = ctx.binaries.get("solver_big")
    if not exe or not ctx.sh(f"test -x {join([exe])}").ok:
        return Verdict(
            BLOCKED, reason="the optional program solver_big is not built (no rocSOLVER/rocBLAS found by CMake)"
        )
    hw = ctx.hw()
    scale = work_scale(int(hw.get("cu_count") or 0))
    ne = int(os.environ.get("ROCM_TEST_PROFILER_EIG_N") or scaled(20000, 2000, 0.3333, scale))
    g = (ctx.facts().get("rocr_visible_devices") or "0").split(",")[0]
    mem = int(ctx.tool("profile_tools.py", "device_mem", g) or 0)
    nl = int(os.environ.get("ROCM_TEST_PROFILER_SOLVER_N") or lu_size(mem, scale))
    n = repeats(3)
    bad, unf = [], []
    ev: dict = {"n_lu": nl, "n_eig": ne}
    for r in range(1, n + 1):
        d = ctx.path(f"t{r}")
        rr = ctx.run(
            [
                ctx.rocprofv3,
                "--kernel-trace",
                "--pmc",
                "SQ_WAVES",
                "GRBM_GUI_ACTIVE",
                "--output-format",
                "csv",
                "-d",
                d,
                "-o",
                "run",
                "--",
                exe,
                str(nl),
                str(ne),
            ],
            cwd=ctx.work,
            timeout=7200,
            label=f"run{r}",
        )
        solver = next(iter(re.findall(r"^SOLVER.*$", rr.output, re.M)), "")
        rows = ctx.tool("check_counter_rows.py", d, "2", timeout=1800)
        lost = len(re.findall(r"(?im)^.*(lost|drop|overflow).*$", rr.output))
        ctx.log(f"run {r}: rc={rr.rc} {solver} | {rows.splitlines()[0] if rows else '-'} | lost-data messages: {lost}")
        ev[f"run{r}_missing"] = field(rows.splitlines()[0] if rows else "", "missing")
        b, u = run_checks(r, rr.rc, solver, rows.splitlines()[0] if rows else "")
        bad += b
        if u:
            unf.append(u)
        ctx.rm(d)
    reported = [f"dispatches without counter rows (reported, not judged): {','.join(unf)}"] if unf else []
    return Verdict.from_findings(
        [Finding("", b, b) for b in bad],
        reported=reported,
        evidence=ev,
        metrics={"runs_with_missing_counter_rows": float(len(unf))},
    )

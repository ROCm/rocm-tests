# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unified memory: GPU page faults and their KFD records.

um_app takes ROCM_TEST_PROFILER_UM_MIB (default 512) MiB, lets the CPU and a GPU kernel take turns on it for 8 rounds
and allocates it again every round (managed memory with hipMallocManaged, and system memory from malloc). With XNACK on
(HSA_XNACK=1) every round maps new ranges, one handled GPU fault per 2 MiB range, so a complete KFD trace has
rounds x MiB / 2 page-fault records and, for system memory, at least as many unmap records. The driver's own fault
counter is reported. Modes: unprofiled (2 runs), --kfd-trace, --sys-trace, --kernel-trace; XNACK on and off (off:
managed only, no faults). Oracle: every run computes the right result and exits 0 (an unprofiled run that fails is
INFRA_ERROR, a profiled one that exits non-zero or by a signal a new failure); under --kfd-trace and --sys-trace a
readable rocpd database is written, the records have valid time stamps, page-fault records are 0 with XNACK off, and
with XNACK on there are page-fault records on any GPU: on an APU (MI300A; no migration) exactly rounds x MiB / 2
(unmap records at least that many for system memory), on a discrete GPU at least one (the exact count is reported
only: migration changes it). The time per mode against unprofiled is reported.
"""

from __future__ import annotations

import os
import re

from tests.common.profiler.hw_profile import supports
from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import check, read_problem, run_exit, with_problems

ROUNDS = 8
MIB_ENV = "ROCM_TEST_PROFILER_UM_MIB"
MODES = {"none": None, "none2": None, "kfd": ["--kfd-trace"], "sys": ["--sys-trace"], "kernel": ["--kernel-trace"]}
UM = re.compile(r"^UM .*$", re.M)


def field(line: str, key: str) -> str:
    m = re.search(rf"(?:^| ){key}=(\S+)", " " + (line or ""))
    return m.group(1) if m else ""


def judge_records(tag: str, m: str, xnack: int, alloc: str, apu: bool, c: dict, want: int) -> list[str]:
    """Record problems of one --kfd-trace / --sys-trace run (c: fidelity_check kfd_um)."""
    if int(c.get("dbs", 0)) <= 0:
        return [f"{tag}_{m}_no_rocpd_database"]
    bad = []
    fr, ur = int(c.get("faults_rec", 0)), int(c.get("unmaps_rec", 0))
    if int(c.get("bad_time", 0)) != 0:
        bad.append(f"{tag}_{m}_records_end_before_start")
    if xnack == 0:
        if fr != 0:
            bad.append(f"{tag}_{m}_fault_records_without_xnack={fr}")
    elif apu:
        if fr != want:
            bad.append(f"{tag}_{m}_fault_records_{fr}_of_{want}")
        if alloc != "managed" and ur < want:
            bad.append(f"{tag}_{m}_unmap_records_{ur}_of_{want}")
    elif fr <= 0:
        bad.append(f"{tag}_{m}_no_fault_records_with_xnack")
    return bad


def pct(a: float, b: float, v: float) -> float:
    m = (a + b) / 2
    return round(100 * (v / m - 1), 1) if m > 0 else -1.0


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - the script's loops in order
    hw = ctx.hw()
    if not supports("xnack", hw):
        return Verdict(UNSUPPORTED, reason=f"XNACK (GPU page-fault retry) not supported on {hw.get('gfx')}")
    mib = int(os.environ.get(MIB_ENV, "512"))
    want = ROUNDS * mib // 2
    info = ctx.run([f"{ctx.node.rock_dir}/bin/rocminfo"], cwd=ctx.work, timeout=120, no_core=False, label="rocminfo")
    apu = bool(re.search(r"Marketing Name:.*MI300A", info.output or ""))
    exe = ctx.binaries["um_app"]
    bad: list[str] = []
    ev: dict = {"apu": int(apu), "mib": mib, "rounds": ROUNDS, "expected_fault_records": want}
    wall: dict[str, float] = {}
    problems: list = []
    for x in (1, 0):
        for a in ("managed", "malloc"):
            if x == 0 and a == "malloc":
                continue
            tag = f"x{x}_{a}"
            for m, opts in MODES.items():
                d = ctx.path(f"t_{x}_{a}_{m}")
                app = [exe, a, str(mib), str(ROUNDS), "realloc"]
                argv = app if opts is None else [ctx.rocprofv3, *opts, "-d", d, "-o", "run", "--", *app]
                rr = ctx.run(argv, cwd=ctx.work, timeout=900, env={"HSA_XNACK": str(x)}, label=f"{tag}_{m}")
                um = UM.search(rr.output or "")
                line = um.group(0) if um else ""
                c = check(ctx, "kfd_um", d) if opts else {}
                ctx.log(f"xnack={x} {a} {m}: {line} {c or ''}")
                if opts is None and not line:
                    return Verdict(
                        INFRA_ERROR, reason=f"unprofiled um_app printed no result (xnack={x} {a} {m})", evidence=ev
                    )
                ex = run_exit(rr, f"{tag}_{m}", profiled=opts is not None)
                if isinstance(ex, str):
                    return Verdict(INFRA_ERROR, reason=ex, evidence=ev)
                problems.append(ex)
                if opts:
                    problems.append(read_problem(f"{tag}_{m}", c))
                if field(line, "ok") != "1":
                    bad.append(f"{tag}_{m}_wrong_result")
                df = field(line, "kfd_faults")
                if field(line, "kfd_readable") != "1":
                    df = f"not_read(kfd_readable={field(line, 'kfd_readable')})"
                try:
                    wall[f"{tag}_{m}"] = float(field(line, "wall_ms"))
                except ValueError:
                    wall[f"{tag}_{m}"] = 0.0
                if m == "none":
                    ev[f"{tag}_driver_faults"] = df
                if m in ("kfd", "sys"):
                    ev[f"{tag}_{m}_fault_records"] = c.get("faults_rec")
                    if a == "malloc":
                        ev[f"{tag}_{m}_unmap_records"] = c.get("unmaps_rec")
                    bad += judge_records(tag, m, x, a, apu, c, want)
                ctx.rm(d)
            for m in ("kfd", "sys", "kernel"):
                ev[f"{tag}_{m}_time_pct"] = pct(wall[f"{tag}_none"], wall[f"{tag}_none2"], wall[f"{tag}_{m}"])
    b = wall.get("x0_managed_none", 0.0)
    ev["xnack_cost_x"] = round(wall.get("x1_managed_none", 0.0) / b, 2) if b > 0 else -1
    return with_problems(Verdict.from_findings([Finding("", "unified_memory", x) for x in bad], evidence=ev), problems)

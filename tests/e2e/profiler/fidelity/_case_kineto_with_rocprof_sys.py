# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Kineto (torch.profiler) with another AMD tool in the same process.

The torch.profiler benchmark (a transformer training step, 40 profiled steps) alone, then under rocprof-sys-run --rocm
with rocpd output. ROCM_TEST_PROFILER_ROCPROF_SYS_DIR names a rocprof-sys install (bin/) of the same ROCm build for
environments without one in --rock-dir; without rocprof-sys the case is a TEST PLATFORM skip. Oracle: torch.profiler
records GPU events alone (else INFRA_ERROR, or the known clock-gap defect on a host suspended since boot); under
rocprof-sys both torch.profiler records GPU events and rocprof-sys records kernels, or the conflict is reported (a
message about a conflict or a tool that cannot register, while at least one tool recorded data). torch.profiler
recording no GPU events under rocprof-sys while rocprof-sys records kernels is the known defect.
"""

from __future__ import annotations

import json
import os
import re

from tests.common.profiler.command import join
from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._torch import torch_preconditions
from tests.e2e.profiler.fidelity._util import DRIVERS, records

SYS_DIR_ENV = "ROCM_TEST_PROFILER_ROCPROF_SYS_DIR"
CONFLICT = re.compile(r"conflict|already registered|cannot (register|configure|initiali[sz]e)", re.I)
KNOWN = "kineto_under_rocprof_sys"
GAP_KNOWN = "kineto_clock_gap"


def tprof_events(output: str) -> int:
    m = re.search(r"^TPROF (.*)$", output or "", re.M)
    try:
        return int(json.loads(m.group(1)).get("gpu_events", 0)) if m else 0
    except ValueError:
        return 0


def judge(ev0: int, ev: int, k: int, rc: int, output: str, clock_gap_s: float) -> tuple[str, str, str | None]:
    """(status, reason or check, known key): status PASS / FAIL / INFRA_ERROR."""
    if ev0 <= 0 and clock_gap_s > 1.0:
        return "FAIL", "torch.profiler_records_nothing_without_rocprof-sys", GAP_KNOWN
    if ev0 <= 0:
        return INFRA_ERROR, "torch.profiler records nothing without rocprof-sys", None
    if rc in (126, 127) or "error while loading shared libraries" in (output or ""):
        m = re.search(r"lib[^:]*: cannot open", output or "")
        return INFRA_ERROR, f"rocprof-sys does not start ({m.group(0) if m else rc})", None
    if ev > 0 and k > 0:
        return "PASS", "", None
    if CONFLICT.search(output or "") and (ev > 0 or k > 0):
        return "PASS", "conflict_reported", None
    return "FAIL", "one_tool_silently_recorded_nothing", KNOWN if ev == 0 and k > 0 else None


def run(ctx: CaseContext) -> Verdict:
    v = torch_preconditions(ctx)
    if v:
        return v
    base = os.environ.get(SYS_DIR_ENV) or ctx.node.rock_dir
    rs = f"{base}/bin/rocprof-sys-run"
    if not ctx.sh(f"test -x {join([rs])}").ok:
        return Verdict(UNSUPPORTED, reason=f"rocprof-sys is not in this installation ({rs}; set {SYS_DIR_ENV})")
    bench = [ctx.torch_python, ctx.staged_path(DRIVERS, "torch_prof_bench.py"), "cuda", "train"]
    alone = ctx.run(bench, cwd=ctx.work, timeout=600, label="alone")
    ev0 = tprof_events(alone.output)
    d = ctx.path("rs")
    env = {"ROCPROFSYS_USE_ROCPD": "1", "ROCPROFSYS_OUTPUT_PATH": d}
    rr = ctx.run([rs, "--rocm", "--", *bench], cwd=ctx.work, timeout=900, env=env, label="run")
    ev = tprof_events(rr.output)
    k = int(records(ctx, d).get("rocpd", {}).get("kernel", 0))
    ctx.rm(d)
    gap = float(ctx.facts().get("clock_gap_s") or 0.0)
    x = {
        "rc": rr.rc,
        "torch_profiler_gpu_events_alone": ev0,
        "torch_profiler_gpu_events": ev,
        "rocprof_sys_kernels": k,
        "clock_gap_s": round(gap, 3),
    }
    ctx.log(str(x))
    status, why, known = judge(ev0, ev, k, rr.rc, rr.output, gap)
    if status == INFRA_ERROR:
        return Verdict(INFRA_ERROR, reason=why, evidence=x)
    if status == "PASS":
        if why:
            x["note"] = why
        return Verdict.from_findings([], evidence=x).mark_checked(KNOWN)
    v = Verdict.from_findings([Finding("run", why, str(x), known)], evidence=x)
    return v if known == GAP_KNOWN else v.mark_checked(KNOWN)

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PC samples come from every XCC and from code that was running.

opt_app long (8 long kernels on all CUs) under host-trap PC sampling (1 ms) with kernel trace, CSV. Oracle: there are
samples; every sample belongs to a recorded dispatch and has a decoded instruction. Then the same run with JSON output:
there are samples, and they come from every XCC of the GPU under test (hw_id.chiplet; the CSV writer has no hardware-id
column, reported as csv_has_hw_id).
"""

from __future__ import annotations

from tests.common.profiler.hw_profile import supports
from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import check, opt_app_ok

PCS = [
    "--pc-sampling-beta-enabled",
    "--pc-sampling-unit",
    "time",
    "--pc-sampling-method",
    "host_trap",
    "--pc-sampling-interval",
    "1000",
]


def judge_csv(r: dict) -> list[str]:
    if int(r.get("samples", 0)) <= 0:
        return ["no_samples"]
    bad = []
    if r.get("outside_dispatches") != 0:
        bad.append(f"outside_dispatches={r.get('outside_dispatches')}")
    if r.get("no_instruction") != 0:
        bad.append(f"no_instruction={r.get('no_instruction')}")
    return bad


def judge_json(j: dict, xccs: int) -> list[str]:
    if int(j.get("json_samples", 0)) <= 0:
        return ["no_samples_in_json"]
    if j.get("json_xccs_seen") != xccs:
        return [f"samples_missing_from_some_xccs({j.get('json_xccs_seen')}_of_{xccs})"]
    return []


def run(ctx: CaseContext) -> Verdict:
    hw = ctx.hw()
    if hw.get("avail_ok") is False:
        return Verdict(INFRA_ERROR, reason=f"rocprofv3-avail failed ({hw.get('avail_error')})")
    if not supports("pcs_host_trap", hw):
        return Verdict(UNSUPPORTED, reason=f"host-trap PC sampling not supported on {hw.get('gfx')}")
    exe = ctx.binaries["opt_app"]
    xcc = int(hw.get("num_xcc") or 1)
    d = ctx.path("t")
    rr = ctx.run(
        [ctx.rocprofv3, "--kernel-trace", *PCS, "-f", "csv", "-d", d, "-o", "run", "--", exe, "long"],
        cwd=ctx.work,
        timeout=600,
        label="run",
    )
    v = opt_app_ok(ctx, rr.output, "run", ["long"])
    if v:
        return v
    res = check(ctx, "pcs_csv", d, str(xcc))
    ctx.rm(d)
    ctx.log(str(res))
    bad = judge_csv(res)
    if bad:
        return Verdict.from_findings([Finding("csv", b, str(res)) for b in bad], evidence=res)
    j = ctx.path("j")
    rr = ctx.run(
        [ctx.rocprofv3, *PCS, "-f", "json", "-d", j, "-o", "run", "--", exe, "long"],
        cwd=ctx.work,
        timeout=600,
        label="run_json",
    )
    v = opt_app_ok(ctx, rr.output, "run_json", ["long"])
    if v:
        return v
    js = check(ctx, "pcs_json", j)
    ctx.rm(j)
    ev = {**res, **js, "csv_has_hw_id": "no" if res.get("xcc_column") == "none" else "yes"}
    ctx.log(str(ev))
    return Verdict.from_findings([Finding("json", b, str(js)) for b in judge_json(js, xcc)], evidence=ev)

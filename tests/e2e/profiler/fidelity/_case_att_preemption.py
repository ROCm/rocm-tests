# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Thread trace across preemption.

opt_app long (8 long kernels) under --att with every shader engine, a 1 GiB buffer and k_long selected, once alone
and once while a neighbour process (opt_app many 10) starts and exits on the same GPU every 100 ms. Oracle: the run with
the neighbour exits 0, writes decoded per-wave output, and its log has no decoder error and no "Data Lost" line. A full
thread-trace buffer truncates every per-SE file and the decoder then says only "Data Lost" (a known defect): when the
run without the neighbour already lost data the comparison is INCONCLUSIVE.
"""

from __future__ import annotations

import re

from tests.common.profiler.hw_profile import se_mask, supports
from tests.common.profiler.verdict import INCONCLUSIVE, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import DRIVERS, check, opt_app_ok

DECODER_ERR = re.compile(r"decod.*(error|fail)|invalid trace", re.I)
DATA_LOST = re.compile(r"Data Lost", re.I)


def summary(rc: int, att: dict, output: str) -> dict:
    lines = (output or "").splitlines()
    return {
        "rc": rc,
        "att_files": int(att.get("att_files", 0)),
        "decoded_json": int(att.get("decoded_json", 0)),
        "decoder_errors": sum(1 for x in lines if DECODER_ERR.search(x)),
        "data_lost": sum(1 for x in lines if DATA_LOST.search(x)),
    }


def judge(plain: dict, churn: dict) -> str:
    """'inconclusive', 'pass' or 'fail'."""
    if plain["data_lost"] != 0:
        return "inconclusive"
    ok = churn["rc"] == 0 and churn["decoder_errors"] == 0 and churn["data_lost"] == 0 and churn["decoded_json"] > 0
    return "pass" if ok else "fail"


def run(ctx: CaseContext) -> Verdict:
    hw = ctx.hw()
    if not supports("att", hw):
        return Verdict(UNSUPPORTED, reason=f"thread trace not supported on {hw.get('gfx') or 'this GPU'}")
    exe = ctx.binaries["opt_app"]
    driver = ctx.staged_path(DRIVERS, "fidelity_driver.py")
    res, raw = {}, {}
    for tag, nb in (("plain", False), ("churn", True)):
        d = ctx.path(tag)
        prof = [
            ctx.rocprofv3,
            "--att",
            "--att-shader-engine-mask",
            se_mask("all", hw),
            "--att-buffer-size",
            "1073741824",
            "--kernel-include-regex",
            "k_long",
            "-d",
            d,
            "-o",
            "run",
            "--",
            exe,
            "long",
        ]
        args = ["churn", "--log", ctx.path(f"{tag}.log"), "--neighbour-log", ctx.path(f"{tag}_neighbour.log")]
        _, r = ctx.node.python_script(
            driver,
            [*args, *(["--neighbour"] if nb else []), "--", *prof, "::neighbour::", exe, "many", "10"],
            timeout=1500,
            label=tag,
            cwd=ctx.work,
        )
        res[tag] = summary(int(r.get("rc", -1)), check(ctx, "att_summary", d), r.get("output", ""))
        raw[tag] = r
        ctx.log(f"{tag}: {res[tag]} neighbour_runs={r.get('neighbour_runs')}")
        ctx.rm(d)
    for tag in ("plain", "churn"):
        v = opt_app_ok(ctx, raw[tag].get("output", ""), tag, ["long"])
        if v:
            return v
    v = opt_app_ok(ctx, raw["churn"].get("neighbour_output", ""), "churn_neighbour")
    if v:
        return v
    ev = {"plain": res["plain"], "churn": res["churn"], "neighbour_runs": raw["churn"].get("neighbour_runs")}
    state = judge(res["plain"], res["churn"])
    if state == "inconclusive":
        return Verdict(INCONCLUSIVE, reason="thread-trace buffer full without the neighbour (Data Lost)", evidence=ev)
    if state == "pass":
        return Verdict.from_findings([], evidence=ev)
    return Verdict.from_findings([Finding("churn", "thread_trace_across_preemption", str(res["churn"]))], evidence=ev)

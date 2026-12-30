# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Thread trace across preemption.

opt_app long (8 long kernels) under --att with every shader engine, a 1 GiB buffer and k_long selected, once alone
and once while a neighbour process (opt_app many 10) starts and exits on the same GPU every 100 ms (each neighbour run
in its own session, killed after 60 s). Oracle: both runs exit 0 (a non-zero exit, a signal or no exit status is a new
failure); the run without the neighbour writes decoded per-wave output without a decoder error; the run with the
neighbour writes decoded per-wave output, and its log has no decoder error and no "Data Lost" line. A full thread-trace
buffer truncates every per-SE file and the decoder then says only "Data Lost" (a known defect): when the run without
the neighbour already lost data the comparison is INCONCLUSIVE. A neighbour run that fails or hangs is INFRA_ERROR.
On gfx950 (MI350X/MI355X: 32 shader engines traced) the decoder's "Data Lost" without a buffer-full message is the
documented bandwidth loss (the thread-trace documentation: data is dropped for hardware bandwidth limitations; trace
fewer shader engines), which happens without any neighbour too: when the run with the neighbour lost data and is
otherwise complete, the run without it is repeated up to ALONE_REPEATS times; if one of them shows the same loss, it is
reported (not judged) and the case passes, else the loss across preemption fails. Other GPUs judge it as above.
"""

from __future__ import annotations

import re

from tests.common.profiler.hw_profile import se_mask, supports
from tests.common.profiler.verdict import INCONCLUSIVE, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import DRIVERS, check, driver_exit, opt_app_ok, with_problems

DECODER_ERR = re.compile(r"decod.*(error|fail)|invalid trace", re.I)
DATA_LOST = re.compile(r"Data Lost", re.I)
# the SDK's and aqlprofile's buffer-full warnings: a "Data Lost" with one of them is a full buffer, not bandwidth
BUFFER_FULL = re.compile(r"buffer (is )?full|full buffer", re.I)
DOCUMENTED_LOSS_GFX = ("gfx950",)
ALONE_REPEATS = 4


def summary(rc: int, att: dict, output: str) -> dict:
    lines = (output or "").splitlines()
    return {
        "rc": rc,
        "att_files": int(att.get("att_files", 0)),
        "decoded_json": int(att.get("decoded_json", 0)),
        "decoder_errors": sum(1 for x in lines if DECODER_ERR.search(x)),
        "data_lost": sum(1 for x in lines if DATA_LOST.search(x)),
        "buffer_full": sum(1 for x in lines if BUFFER_FULL.search(x)),
    }


def bandwidth_loss_only(r: dict) -> bool:
    """The run is complete apart from the decoder's "Data Lost" without a buffer-full message (the bandwidth loss)."""
    return (
        r["rc"] == 0
        and r["decoder_errors"] == 0
        and r["decoded_json"] > 0
        and r["data_lost"] > 0
        and not r.get("buffer_full")
    )


def documented_loss(gfx: str, churn: dict, alone: list[dict]) -> bool:
    """gfx950: the run with the neighbour lost data only by bandwidth and a run without the neighbour did the same."""
    return (
        str(gfx).startswith(DOCUMENTED_LOSS_GFX)
        and bandwidth_loss_only(churn)
        and any(bandwidth_loss_only(a) for a in alone)
    )


def judge(plain: dict, churn: dict) -> str:
    """'inconclusive', 'pass', 'fail' (the run with the neighbour) or 'fail_plain' (the run without it wrote no decoded
    output or a decoder error: the thread trace failed without any preemption)."""
    if plain["data_lost"] != 0:
        return "inconclusive"
    if plain["decoded_json"] <= 0 or plain["decoder_errors"] != 0:
        return "fail_plain"
    ok = churn["rc"] == 0 and churn["decoder_errors"] == 0 and churn["data_lost"] == 0 and churn["decoded_json"] > 0
    return "pass" if ok else "fail"


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - two runs, the neighbour checks, then the gfx950 repeat rule
    hw = ctx.hw()
    if not supports("att", hw):
        return Verdict(UNSUPPORTED, reason=f"thread trace not supported on {hw.get('gfx') or 'this GPU'}")
    exe = ctx.binaries["opt_app"]
    driver = ctx.staged_path(DRIVERS, "fidelity_driver.py")
    res, raw = {}, {}

    def one(tag: str, nb: bool) -> tuple[dict, dict]:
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
        sm = summary(int(r.get("rc", -1)), check(ctx, "att_summary", d), r.get("output", ""))
        ctx.log(f"{tag}: {sm} neighbour_runs={r.get('neighbour_runs')}")
        ctx.rm(d)
        return sm, r

    for tag, nb in (("plain", False), ("churn", True)):
        res[tag], raw[tag] = one(tag, nb)
    for tag in ("plain", "churn"):
        v = opt_app_ok(ctx, raw[tag].get("output", ""), tag, ["long"])
        if v:
            return v
    v = opt_app_ok(ctx, raw["churn"].get("neighbour_output", ""), "churn_neighbour")
    if v:
        return v
    nb = raw["churn"]
    ev = {
        "plain": res["plain"],
        "churn": res["churn"],
        "neighbour_runs": nb.get("neighbour_runs"),
        "neighbour_failed": nb.get("neighbour_failed"),
        "neighbour_timeouts": nb.get("neighbour_timeouts"),
    }
    if nb.get("neighbour_failed") or nb.get("neighbour_timeouts"):
        return Verdict(
            INFRA_ERROR,
            reason=f"the neighbour (unprofiled opt_app many 10) failed in {nb.get('neighbour_failed')} of "
            f"{nb.get('neighbour_runs')} runs ({nb.get('neighbour_timeouts')} killed after 60 s)",
            evidence=ev,
        )
    problems = [driver_exit(raw[t], t) for t in ("plain", "churn")]
    gfx = str(hw.get("gfx") or "")
    state = judge(res["plain"], res["churn"])
    alone = [res["plain"]]
    if (
        str(gfx).startswith(DOCUMENTED_LOSS_GFX)
        and state in ("fail", "inconclusive")
        and bandwidth_loss_only(res["churn"])
    ):
        k = 0
        while not documented_loss(gfx, res["churn"], alone) and k < ALONE_REPEATS:
            k += 1
            alone.append(one(f"plain_{k}", False)[0])
        if documented_loss(gfx, res["churn"], alone):
            n_lost = sum(1 for a in alone if bandwidth_loss_only(a))
            ev["alone_runs"] = alone
            return with_problems(
                Verdict(
                    PASS,
                    evidence=ev,
                    reported=[
                        f"thread trace with every shader engine on {gfx} lost data by bandwidth ('Data Lost', no "
                        f"buffer-full message) with the neighbour and in {n_lost} of {len(alone)} runs without it: the "
                        "documented bandwidth loss (trace fewer shader engines), reported, not judged"
                    ],
                ),
                problems,
            )
        ev["alone_runs"] = alone
    if state == "inconclusive":
        v = Verdict(INCONCLUSIVE, reason="thread-trace buffer full without the neighbour (Data Lost)", evidence=ev)
    elif state == "pass":
        v = Verdict.from_findings([], evidence=ev)
    elif state == "fail_plain":
        v = Verdict.from_findings([Finding("plain", "thread_trace_without_preemption", str(res["plain"]))], evidence=ev)
    else:
        v = Verdict.from_findings([Finding("churn", "thread_trace_across_preemption", str(res["churn"]))], evidence=ev)
    return with_problems(v, problems)

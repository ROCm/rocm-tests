# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Per-dispatch counters (rocprofv3 --pmc) in two processes on one GPU at the same time.

pmc_fixed launches 2,000 kernels of a fixed size, so SQ_WAVES is the same for every dispatch; both processes start
launching together (barrier file). SQ_WAVES_RESTORED is collected with it where the GPU has it: a process starting or
exiting on the GPU preempts the other's queues (by design on the same GPU), and a preempted dispatch counts its restored
waves again, as the ROCm counter reference documents; such a dispatch (SQ_WAVES - SQ_WAVES_RESTORED = solo value) is
reported, not counted as wrong. Oracle: in the pair on one GPU every other dispatch reports the solo value; the first
process must have all its dispatches, and so must the second unless rocprofv3 refused its session with a message
(``refusal_outcome``; a refused session may write nothing). Every profiled run must exit 0 (a crash after the CSV is
written is a finding) and the solo run must record counter rows. A pair on two GPUs is reported as a control when the
case is given two GPUs.
"""

from __future__ import annotations

from tests.common.profiler.node_helper.refusal import refusal_outcome
from tests.common.profiler.verdict import PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._counters import need_counters
from tests.e2e.profiler.perturbation._util import (
    checked,
    drive,
    gpus,
    hw_counter,
    no_result,
    run_exits,
    with_exit_findings,
)

DISP = 2000
KEYS = ("n", "wrong", "explained", "unexplained", "xcc_share")


def _exit_runs(res: dict) -> tuple[list[dict], list[str]]:
    """judge_exit arguments of every profiled process, and the reported lines of a refused second session."""
    runs, reported = [], []
    for run in ("solo", "pair", "two_gpus"):
        r = res.get(run) or {}
        for who, rc in (r.get("rc") or {}).items():
            text = (r.get("tail") or {}).get(who, "")
            if run == "pair" and who == "b":
                ref = refusal_outcome(rc, text, program_ran=bool((r.get("ready") or {}).get(who)))
                if ref.refused:
                    reported.append(f"second --pmc session refused: {ref.message}")
                    continue
            runs.append({"rc": rc, "profiled": True, "where": f"{run}_{who}", "text": text})
    return runs, reported


def judge(res: dict, disp: int = DISP, restored_counter: str = "") -> Verdict:
    runs, reported = _exit_runs(res)
    exits, infra = run_exits(runs)
    if infra:
        return infra
    ref = (res.get("solo") or {}).get("a", {}).get("mode")
    if ref is None:
        return with_exit_findings(
            Verdict.from_findings([Finding("solo", "solo_run_recorded_no_counter_rows", "no SQ_WAVES rows")]), exits
        )
    a = res.get("pair_a") or {}
    b = res.get("pair_b") or {}
    b_refused = bool(reported)
    t = {k: sum(int(p.get(k, 0)) for p in (a, b)) for k in KEYS}
    ev = {
        "solo_value": ref,
        "pair_dispatches": t["n"],
        "pair_a_dispatches": int(a.get("n", 0)),
        "pair_b_dispatches": int(b.get("n", 0)),
        "pair_wrong": t["wrong"],
        "preempted_restored_waves": t["explained"],
        "pair_wrong_unexplained": t["unexplained"],
        "unexplained_xcc_share_multiples": t["xcc_share"],
        "restored_counter": restored_counter or "unavailable",
        "pair_rc": (res.get("pair") or {}).get("rc"),
        "solo_rc": (res.get("solo") or {}).get("rc"),
    }
    if "two_gpus" in res:
        ev["two_gpu_offmode"] = res["two_gpus"].get("a", {}).get("off_mode")
        ev["two_gpu_rc"] = res["two_gpus"].get("rc")
    findings = []
    if int(a.get("n", 0)) < disp:
        findings.append(
            Finding("pair_same_gpu", "first_process_recorded_fewer_dispatches", f"{int(a.get('n', 0))} < {disp}")
        )
    if not b_refused and int(b.get("n", 0)) < disp:
        findings.append(
            Finding("pair_same_gpu", "second_process_recorded_fewer_dispatches", f"{int(b.get('n', 0))} < {disp}")
        )
    if t["explained"] > 0:
        reported.append(
            f"{t['explained']} preempted dispatches count their restored waves again (documented counter behaviour)"
        )
    if t["unexplained"] > 0:
        findings.append(
            Finding(
                "pair_same_gpu",
                "counter_values_differ_from_solo",
                f"{t['unexplained']} of {t['n']} dispatches off the solo value {ref:g} "
                f"({t['xcc_share']} in multiples of one XCC's share)",
                "concurrent_counter_sessions",
            )
        )
    findings += exits
    if not findings:
        return Verdict(PASS, reported=reported, evidence=ev)
    return Verdict.from_findings(findings, reported=reported, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    v = need_counters(ctx, "SQ_WAVES")
    if v:
        return v
    rs = hw_counter(ctx, "SQ_WAVES_RESTORED")
    spec = {
        "bin": ctx.binaries["pmc_fixed"],
        "disp": DISP,
        "spin": 20000,
        "restored": rs,
        "num_xcc": ctx.hw().get("num_xcc") or 1,
        "gpus": gpus(ctx),
    }
    res, tail = drive(ctx, "pmc_two_process.py", spec, timeout=900)
    if res is None:
        return no_result("pmc_two_process.py", tail)
    return checked(judge(res, DISP, rs), "concurrent_counter_sessions")

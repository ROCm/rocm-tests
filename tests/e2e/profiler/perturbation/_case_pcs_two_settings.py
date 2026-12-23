# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Two processes PC-sampling with different settings, on one GPU and on two.

KFD shares one PC-sampling session per GPU and refuses a second process that asks for other settings.
  same GPU:  the second rocprofv3 fails with a message that names the conflict (another session with other settings),
             or both run with the samples they asked for; the first keeps sampling.
  other GPU: process A sees only the GPU under test, process B only the second GPU; B must sample normally.
A refusal is judged by the shared rule (``refusal_outcome``: non-zero exit that is not a crash or time limit, the
program did not run); a line naming the other session makes it "names the conflict". The generic "configuration is not
supported on any of the agents" refusal is the known message defect; a refusal of B on the other GPU is the known
hidden-GPU session defect; a crash, time limit or B without samples is new, and so is any unreadable sample file.
Oracle: both parts pass (the other-GPU part needs a second GPU; with one GPU it is reported as not run).
"""

from __future__ import annotations

import re

from tests.common.profiler.node_helper.refusal import refusal_outcome
from tests.common.profiler.verdict import INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import (
    checked,
    drive,
    gpus,
    need_feature,
    no_result,
    opt_app_verdict,
    run_exits,
)

CLEAR = re.compile(r"exist|conflict|already|busy|in.use|active.session", re.I)
GENERIC = re.compile(r"PC sampling configuration is not supported on any of the agents", re.I)
# a run that is neither a refusal nor a sampling run: its exit status is judged by the shared rule
NOT_REFUSED = "second_process_ended_without_a_refusal"


def _text(r: dict) -> str:
    return r.get("b_tail") or (r.get("msg") or "").replace("_", " ")


def classify_same(r: dict) -> str:
    """ok (refused naming the conflict), ok_both_sampled, refused_with_a_message_that_does_not_name_the_conflict,
    second_process_failed_without_a_message, second_process_got_no_samples (exit 0) or NOT_REFUSED (crash, time limit,
    program ran: the exit-status rule reports it)."""
    rb, sb, text = r.get("rb"), int(r.get("sb") or 0), _text(r)
    if rb == 0:
        return "ok_both_sampled" if sb > 0 else "second_process_got_no_samples"
    rf = refusal_outcome(rb, text, program_ran=bool(r.get("b_ran")))
    if not (rf.refused or rf.why.startswith("no_message")):
        return NOT_REFUSED
    if any(CLEAR.search(x) for x in text.splitlines()):
        return "ok"
    if rf.refused:
        return "refused_with_a_message_that_does_not_name_the_conflict"
    return "second_process_failed_without_a_message"


def _unreadable(part: str, r: dict) -> list[Finding]:
    return [
        Finding(part, f"{who}_samples_unreadable", f"{int(r.get(k) or 0)} PC-sample files could not be read")
        for who, k in (("first", "sa_unreadable"), ("second", "sb_unreadable"))
        if int(r.get(k) or 0)
    ]


def judge(res: dict) -> Verdict:  # noqa: C901 - the checks in their order
    same = res.get("same") or {}
    if same.get("first_ended_early"):
        return Verdict(INFRA_ERROR, reason="first process finished before the second started (part same)")
    v = opt_app_verdict(same.get("opt_app"))
    if v:
        return v
    ev = {k: same.get(k) for k in ("ra", "sa", "rb", "sb", "overlapped")}
    if not same.get("overlapped"):
        return Verdict(INFRA_ERROR, reason="runs did not overlap", evidence=ev)
    if not (same.get("ra") == 0 and int(same.get("sa") or 0) > 0):
        return Verdict.from_findings(
            [
                Finding("same_gpu", "first_process_disturbed", f"rc {same.get('ra')}, {same.get('sa')} samples"),
                *_unreadable("same_gpu", same),
            ],
            evidence=ev,
        )
    other = res.get("other")
    if other and other.get("first_ended_early"):
        return Verdict(INFRA_ERROR, reason="first process finished before the second started (part other)")
    v = opt_app_verdict((other or {}).get("opt_app"))
    if v:
        return v
    s = classify_same(same)
    ev.update(same_gpu=s, b_message=same.get("msg"))
    findings = _unreadable("same_gpu", same)
    if s == NOT_REFUSED or s == "second_process_got_no_samples":
        exits, _ = run_exits([{"rc": same.get("rb"), "profiled": True, "where": "same_gpu_b", "text": _text(same)}])
        findings += exits
    if s == "second_process_got_no_samples":
        findings.append(Finding("same_gpu", s, f"rc 0, {same.get('sb')} samples"))
    elif s != NOT_REFUSED and not s.startswith("ok"):
        known = "pcs_second_session_message" if s.startswith("refused_with") and GENERIC.search(_text(same)) else None
        findings.append(
            Finding("same_gpu", s, same.get("msg") or f"rc {same.get('rb')}, {same.get('sb')} samples", known)
        )
    if other is None:
        o = "not_run_needs_a_second_gpu"
    else:
        ev.update(
            other_gpu_b_rc=other.get("rb"), other_gpu_b_samples=other.get("sb"), other_gpu_a_samples=other.get("sa")
        )
        findings += _unreadable("other_gpu", other)
        exits, _ = run_exits(
            [{"rc": other.get("ra"), "profiled": True, "where": "other_gpu_a", "text": other.get("a_tail", "")}]
        )
        findings += exits
        if other.get("rb") == 0 and int(other.get("sb") or 0) > 0:
            o = "ok"
        else:
            rf = refusal_outcome(other.get("rb"), _text(other), program_ran=bool(other.get("b_ran")))
            if rf.refused:
                o = "refused_on_a_gpu_the_first_cannot_see"
                findings.append(
                    Finding("other_gpu", o, f"rc {other.get('rb')}: {rf.message}", "pcs_session_on_hidden_gpu")
                )
            else:
                o = "second_process_failed_on_the_other_gpu"
                exits, _ = run_exits(
                    [{"rc": other.get("rb"), "profiled": True, "where": "other_gpu_b", "text": _text(other)}]
                )
                findings += exits or [
                    Finding("other_gpu", o, f"rc {other.get('rb')}, {other.get('sb')} samples ({rf.why})")
                ]
    ev["other_gpu"] = o
    if not findings:
        return Verdict(PASS, evidence=ev)
    return Verdict.from_findings(findings, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    v = need_feature(ctx, "pcs_host_trap")
    if v:
        return v
    res, tail = drive(ctx, "pcs_two_settings.py", {"bin": ctx.binaries["opt_app"], "gpus": gpus(ctx)}, timeout=3600)
    if res is None:
        return no_result("pcs_two_settings.py", tail)
    return checked(judge(res), "pcs_second_session_message", "pcs_session_on_hidden_gpu")

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Two processes PC-sampling with different settings, on one GPU and on two.

KFD shares one PC-sampling session per GPU and refuses a second process that asks for other settings.
  same GPU:  the second rocprofv3 fails with a message that names the conflict (another session with other settings),
             or both run with the samples they asked for; the first keeps sampling.
  other GPU: process A sees only the GPU under test, process B only the second GPU; B must sample normally.
Oracle: both parts pass (the other-GPU part needs a second GPU; with one GPU it is reported as not run).
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, PASS, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import checked, drive, gpus, need_feature, no_result, opt_app_verdict

CLEAR = ("exist", "conflict", "already", "busy", "in_use", "active")


def classify_same(r: dict) -> str:
    rb, sb, msg = r.get("rb"), int(r.get("sb") or 0), r.get("msg") or ""
    if rb != 0 and any(w in msg.lower() for w in CLEAR):
        return "ok"
    if rb == 0 and sb > 0:
        return "ok_both_sampled"
    if rb != 0 and msg:
        return "refused_with_a_message_that_does_not_name_the_conflict"
    return "second_process_got_no_samples_and_no_clear_message"


def judge(res: dict) -> Verdict:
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
            [Finding("same_gpu", "first_process_disturbed", f"rc {same.get('ra')}, {same.get('sa')} samples")],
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
    if other is None:
        o = "not_run_needs_a_second_gpu"
    else:
        ev.update(
            other_gpu_b_rc=other.get("rb"), other_gpu_b_samples=other.get("sb"), other_gpu_a_samples=other.get("sa")
        )
        o = "ok" if other.get("rb") == 0 and int(other.get("sb") or 0) > 0 else "refused_on_a_gpu_the_first_cannot_see"
    ev["other_gpu"] = o
    if s.startswith("ok") and (o == "ok" or o.startswith("not_run")):
        return Verdict(PASS, evidence=ev)
    findings = []
    if not s.startswith("ok"):
        known = (
            "pcs_second_session_message" if s.startswith("refused_with") and "not_supported" in same["msg"] else None
        )
        findings.append(
            Finding("same_gpu", s, same.get("msg") or f"rc {same.get('rb')}, {same.get('sb')} samples", known)
        )
    if o.startswith("refused"):
        findings.append(
            Finding("other_gpu", o, f"rc {other.get('rb')}: {other.get('msg')}", "pcs_session_on_hidden_gpu")
        )
    return Verdict.from_findings(findings, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    v = need_feature(ctx, "pcs_host_trap")
    if v:
        return v
    res, tail = drive(ctx, "pcs_two_settings.py", {"bin": ctx.binaries["opt_app"], "gpus": gpus(ctx)}, timeout=3600)
    if res is None:
        return no_result("pcs_two_settings.py", tail)
    return checked(judge(res), "pcs_second_session_message", "pcs_session_on_hidden_gpu")

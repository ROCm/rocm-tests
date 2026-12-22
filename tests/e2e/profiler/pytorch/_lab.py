# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Lab cases: run a ``drivers/lab_torch.py`` command on the node, judge its output, map the result to a Verdict.

Cases that share a command (for example the ten torch.profiler cases of one ``tprof`` run) reuse its output within the
test session: the output is kept per node, GPU set, interpreter and command.

Mapping of the oracle's (verdict, evidence):

  PASS                     PASS (numbers as report metrics; measurements are reported, not judged)
  FAIL with known=<key>    a finding tagged with that known defect (xfail when nothing else failed)
  FAIL with new=<what>     a new finding (the test fails)
  FAIL, neither            the case's rule in UNTAGGED names the known result it shows (xfail), else a new finding
  SKIP_UNSUPPORTED         UNSUPPORTED (TEST PLATFORM skip)
  SKIP_NO_TOOL             BLOCKED
  INCONCLUSIVE             INCONCLUSIVE
  INFRA_ERROR              INFRA_ERROR (the test could not judge the profiler)

A driver output with a ``LAB_INFRA_ERROR <reason>`` line, an oracle exception or a driver that exited non-zero is
INFRA_ERROR. On a host suspended since boot (CLOCK_BOOTTIME ahead of CLOCK_MONOTONIC by more than 1 s) a torch case's
FAIL whose evidence shows no GPU records is the known clock-gap defect (not for the register-disabled control, which
expects no GPU events).
"""

from __future__ import annotations

from collections.abc import Callable
import json
import re

from tests.common.profiler.hw_profile import counter
from tests.common.profiler.verdict import (
    BLOCKED,
    FAIL,
    INCONCLUSIVE,
    INFRA_ERROR,
    PASS,
    UNSUPPORTED,
    Finding,
    Verdict,
)
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.pytorch._cases import GRAPH_STAGE, TorchCase
from tests.e2e.profiler.pytorch._driver import driver_env
from tests.e2e.profiler.pytorch._lab_oracles import ORACLES

_CACHE: dict[tuple, tuple[int, str]] = {}


# FAIL without a known/new tag: the known result it is, judged from the evidence (None = a new failure). The oracles
# tag their known defects themselves, on the defect's own signature, so no case needs a rule today.
UNTAGGED: dict[str, Callable[[dict], str | None]] = {}
NUMERIC = re.compile(r"^-?\d+(\.\d+)?$")


def gpu_records_lost(ev: dict) -> bool:
    """A torch case's evidence shows no GPU records: a GPU count of 0, or every graph replay short (n/n)."""
    for k, v in ev.items():
        v = str(v)
        if re.search(r"gpu_events|kernels|copies_recorded", k) and re.fullmatch(r"0(,0)*", v):
            return True
        if k.startswith("short_") and re.fullmatch(r"(\d+)/\1", v) and not v.startswith("0/"):
            return True
    return False


def judge(case: TorchCase, text: str, rc: int) -> tuple[str, dict]:
    """(verdict, evidence) of one lab output; a broken run of the test itself is INFRA_ERROR."""
    m = re.search(r"^LAB_INFRA_ERROR (.*)$", text, re.M)
    if m:
        return INFRA_ERROR, {"reason": m.group(1).strip()[:160], "lab_rc": rc}
    try:
        v, ev = ORACLES[case.oracle](text)
    except Exception as e:  # an oracle error is the test's own failure, reported as such
        return INFRA_ERROR, {"reason": f"oracle_error:{type(e).__name__}:{e}"[:160], "lab_rc": rc}
    ev = dict(ev, lab_rc=rc)
    if rc != 0 and v in ("PASS", "FAIL", "INCONCLUSIVE"):
        ev = {k: x for k, x in ev.items() if k not in ("known", "new", "kind")}
        return INFRA_ERROR, dict(ev, reason=f"lab_script_exited_{rc}(partial_output)", oracle_verdict=v)
    stuck = re.search(r"^spm_leftover pids=\[([^\]]*)\]", text, re.M)
    if stuck and v in ("PASS", "FAIL", "INCONCLUSIVE"):
        ev = dict(ev, spm_leftover=stuck.group(1), stuck_known="spm_stuck_session")
        return "FAIL", ev
    return v, ev


def apply_clock_gap(case: TorchCase, v: str, ev: dict, gap_s: float) -> dict:
    """Tag lost GPU records on a host suspended since boot as the known clock-gap defect."""
    if case.torch and case.scenario != "t17" and gap_s > 1.0:
        ev = dict(ev, clock_gap_s=round(gap_s, 1))
        if v == "FAIL" and "known" not in ev and gpu_records_lost(ev):
            ev["known"] = "kineto_clock_gap"
            if "new" in ev:  # the oracle's losses are the same lost records
                ev["lost_after_suspend"] = ev.pop("new")
    return ev


def to_verdict(case: TorchCase, v: str, ev: dict) -> Verdict:
    """The sub-area Verdict of an oracle result (see the module docstring)."""
    metrics = {f"{case.scenario}_{k}": float(x) for k, x in ev.items() if NUMERIC.match(str(x)) and k != "lab_rc"}
    if v == "PASS":
        kind = str(ev.get("kind", ""))
        reported = [f"{case.scenario}: {kind}: {ev}"] if kind else []
        return Verdict(PASS, evidence=ev, metrics=metrics, reported=reported)
    if v == "SKIP_UNSUPPORTED":
        return Verdict(UNSUPPORTED, reason=str(ev.get("reason", "not applicable")), evidence=ev)
    if v == "SKIP_NO_TOOL":
        return Verdict(BLOCKED, reason=str(ev.get("reason", "missing tool")), evidence=ev)
    if v == "INCONCLUSIVE":
        return Verdict(INCONCLUSIVE, reason=str(ev.get("reason", "")), evidence=ev, metrics=metrics)
    if v != "FAIL":
        return Verdict(INFRA_ERROR, reason=str(ev.get("reason", v)), evidence=ev)
    detail = " ".join(f"{k}={x}" for k, x in ev.items() if k not in ("known", "new", "lab_rc"))[:600]
    findings = []
    if ev.get("new"):
        findings.append(Finding(case.scenario, "new", f"{ev['new']} ({detail})"))
    for key in [k for k in str(ev.get("known") or "").split(";") if k]:  # one finding per known key
        findings.append(Finding(case.scenario, key, detail, known=key))
    if ev.get("stuck_known"):
        findings.append(Finding(case.scenario, "spm_leftover", str(ev.get("spm_leftover")), known=ev["stuck_known"]))
    if not findings:
        rule = UNTAGGED.get(case.scenario)
        key = rule(ev) if rule else None
        findings.append(Finding(case.scenario, str(ev.get("reason", key or "failed")), detail, known=key))
    return Verdict(FAIL, findings=findings, evidence=ev, metrics=metrics)


def lab_args(case: TorchCase, out_dir: str, binaries: dict[str, str] | None = None) -> list[str]:
    feat_app = (binaries or {}).get("feat_app", "")
    return [a.format(o=out_dir, repeats=repeats(5), repeats2=repeats(2), feat_app=feat_app) for a in case.lab]


# the lab command's budget ends this long before the case's limit, so it prints every run it did or did not start
# and a hung profiled run is that run's finding, not a killed command
LAB_MARGIN_S = 180.0


def lab_budget(case: TorchCase) -> float:
    """Seconds the lab command may use (ROCM_TEST_PROFILER_LAB_BUDGET_S): the case's limit less LAB_MARGIN_S."""
    return max(case.lab_timeout - LAB_MARGIN_S, case.lab_timeout / 2)


def lab_output(ctx: CaseContext, case: TorchCase) -> tuple[int, str, bool]:
    """(rc, output, reused) of the case's lab command; reused when this session already ran it on this node. The
    command gets a budget below the case's limit (``lab_budget``) and the shared graph sessions runner's path."""
    facts = ctx.facts()
    key = (facts.get("hostname"), facts.get("rocr_visible_devices"), ctx.torch_python, case.lab, repeats(5))
    if key in _CACHE:
        rc, text = _CACHE[key]
        return rc, text, True
    driver = ctx.staged_path("drivers", "lab_torch.py")
    hw = ctx.hw()
    env = driver_env(ctx)
    env["PROFILER_TEST_COUNTERS"] = json.dumps({c: counter(c, hw) for c in ("TCC_HIT_sum", "TA_BUSY_avr")})
    env["ROCM_TEST_PROFILER_LAB_BUDGET_S"] = f"{lab_budget(case):.0f}"
    env["PROFILER_TEST_GRAPH_SESSIONS"] = ctx.staged_path(GRAPH_STAGE, "graph_profile_sessions.py")
    rr = ctx.run(
        [ctx.torch_python, driver, *lab_args(case, ctx.path("lab"), ctx.binaries)],
        cwd=ctx.work,
        timeout=case.lab_timeout,
        env=env,
        label=f"lab_{case.lab[0]}",
    )
    if not rr.timed_out:
        _CACHE[key] = (rr.rc, rr.output)
    return rr.rc, rr.output, False

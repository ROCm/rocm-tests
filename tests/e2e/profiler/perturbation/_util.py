# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Controller-side helpers of the perturbation and stability cases: run a node-side driver, read its result, pick
the GPUs a case was given."""

from __future__ import annotations

import json
import re
import statistics

from tests.common.profiler.hw_profile import counter, supports
from tests.common.profiler.node_helper.exit_status import judge_exits
from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict, exit_findings
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._torch import torch_preconditions

RESULT_MARK = "PERTURBATION_RESULT "


def parse_result(output: str) -> dict | None:
    """The driver's last PERTURBATION_RESULT line as a dict, None without one."""
    i = output.rfind(RESULT_MARK)
    if i < 0:
        return None
    try:
        return json.loads(output[i + len(RESULT_MARK) :].split("\n", 1)[0])
    except ValueError:
        return None


def drive(
    ctx: CaseContext,
    script: str,
    spec: dict,
    *,
    timeout: float,
    label: str | None = None,
    env: dict | None = None,
    kfd_wait: float = 60.0,
) -> tuple[dict | None, str]:
    """Run drivers/<script> on the node under the area's run wrapper with the spec as its JSON argument; returns
    (result dict or None, output tail)."""
    full = {"work": ctx.work, "rocprofv3": ctx.rocprofv3, "rock_dir": ctx.node.rock_dir, **spec}
    rr = ctx.run(
        [ctx.node.python, ctx.staged_path("drivers", script), json.dumps(full)],
        cwd=ctx.work,
        timeout=timeout,
        env=env,
        kfd_wait=kfd_wait,
        label=label or script.removesuffix(".py"),
    )
    res = parse_result(rr.output)
    if res is not None:
        res.setdefault("_driver_rc", rr.rc)
        res.setdefault("_driver_timed_out", rr.timed_out)
    return res, rr.output[-3000:]


def no_result(script: str, tail: str) -> Verdict:
    return Verdict(INFRA_ERROR, reason=f"driver {script} gave no result; output tail:\n{tail}")


def gpus(ctx: CaseContext) -> list[str]:
    """ROCr indices of the GPUs the framework gave this case (ROCR_VISIBLE_DEVICES on the node)."""
    v = ctx.facts().get("rocr_visible_devices") or "0"
    return [x.strip() for x in v.split(",") if x.strip()]


def hw_counter(ctx: CaseContext, name: str) -> str:
    return counter(name, ctx.hw())


def need_feature(ctx: CaseContext, feature: str) -> Verdict | None:
    """INFRA_ERROR when rocprofv3-avail failed for a feature it lists, UNSUPPORTED when this GPU lacks it."""
    hw = ctx.hw()
    if feature.startswith(("pcs", "spm")) and hw.get("avail_ok") is False:
        return Verdict(INFRA_ERROR, reason=f"rocprofv3-avail failed ({hw.get('avail_error')})")
    if not supports(feature, hw):
        return Verdict(UNSUPPORTED, reason=f"{feature.replace('_', ' ')} not supported on {hw.get('gfx')}")
    return None


def opt_app_verdict(checks) -> Verdict | None:
    """Verdict of the first opt_app HIPFAIL check that failed (the drivers' opt_app_check, in run order): an unprofiled
    run that fails, or a profiled one that fails without the profiler too, means the workload is broken here
    (INFRA_ERROR); a profiled run that fails only under the profiler is a new failure. None when every check passed."""
    for c in checks or ():
        if not c:
            continue
        if c.get("unprofiled"):
            return Verdict(INFRA_ERROR, reason=f"opt_app HIP call failed unprofiled ({c['label']}: {c['hipfail']})")
        if c.get("noprof_rc") == 0:
            return Verdict(
                FAIL,
                findings=[
                    Finding(c["label"], "opt_app_hip_call_fails_only_under_the_profiler", c["hipfail"]),
                ],
            )
        return Verdict(
            INFRA_ERROR,
            reason=f"opt_app HIP call fails without profiler too ({c['label']}: {c['hipfail']}, "
            f"unprofiled rc {c.get('noprof_rc')})",
        )
    return None


def run_exits(runs) -> tuple[list[Finding], Verdict | None]:
    """The exit status of each run by the shared rule (``node_helper.exit_status.judge_exits``): *runs* are dicts of
    judge_exit's arguments (rc, profiled, where, text, hung, known, expected). Returns (findings of profiled runs that
    exited non-zero, hung or gave no status, tagged known only on the defect's signature; an INFRA_ERROR verdict when an
    unprofiled run failed, else None)."""
    rep = judge_exits([r for r in runs if r])
    if rep.control:
        return [], Verdict(INFRA_ERROR, reason=rep.control_reason)
    return exit_findings(rep.findings), None


def with_exit_findings(v: Verdict, findings: list[Finding]) -> Verdict:
    """*v* with the exit-status findings added: a PASS becomes FAIL; FAIL keeps its findings first; other statuses
    (INFRA_ERROR, BLOCKED, ...) are returned as they are only when there is no exit finding."""
    if not findings:
        return v
    if v.status in (PASS, FAIL):
        v.status = FAIL
        v.findings = [*v.findings, *findings]
        return v
    return Verdict(
        FAIL,
        findings=list(findings),
        reported=[*v.reported, f"other result: {v.status} {v.reason}".strip()],
        evidence=v.evidence,
    )


def torch_precondition(ctx: CaseContext, extra: str = "") -> Verdict | None:
    """The fidelity sub-area's PyTorch precondition (``fidelity._torch.torch_preconditions``): no PyTorch, one without
    ROCm, one built for another ROCm than --rock-dir, or failing *extra* import-time code: not applicable; a ROCm
    PyTorch that sees no GPU: INFRA_ERROR."""
    return torch_preconditions(ctx, extra)


def fnum(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def kv(line: str) -> dict[str, str]:
    """key=value pairs of a program's result line."""
    return dict(re.findall(r"(\w+)=([^\s]+)", line or ""))


def median(values) -> float | None:
    """The median (the mean of the two middle values for an even count), None without values."""
    v = [float(x) for x in values if x is not None]
    return statistics.median(v) if v else None


CLOCK_GAP_KEY = "kineto_clock_gap"


def checked(v: Verdict, *keys: str, clock_gap_s: float | None = None) -> Verdict:
    """Mark the known-defect keys whose checks ran: the oracle's own verdicts (PASS, FAIL) ran them. With clock_gap_s,
    the clock-gap defect (it needs a host suspended since boot) is checked only when the gap is over 1 s and is not
    applicable otherwise."""
    if v.status not in (PASS, FAIL):
        return v
    v.mark_checked(*keys)
    if clock_gap_s is not None:
        if clock_gap_s > 1.0:
            v.mark_checked(CLOCK_GAP_KEY)
        else:
            v.mark_not_applicable(CLOCK_GAP_KEY, f"host not suspended since boot (clock gap {clock_gap_s:.3f} s)")
    return v


def linux_below(kernel: str | None, want: tuple[int, int]) -> bool:
    """True when a Linux release string (uname -r) is older than want; False when it cannot be parsed."""
    m = re.match(r"(\d+)\.(\d+)", kernel or "")
    return bool(m) and (int(m.group(1)), int(m.group(2))) < want


DUP_KEY = "kfd_duplicate_process_registration"


def dup_registration_checked(v: Verdict, kernel: str | None) -> Verdict:
    """The duplicate KFD process registration exists only on Linux 6.17 and later: not applicable below."""
    checked(v, DUP_KEY)
    if linux_below(kernel, (6, 17)):
        v.mark_not_applicable(DUP_KEY, f"Linux {kernel} is older than 6.17")
    return v

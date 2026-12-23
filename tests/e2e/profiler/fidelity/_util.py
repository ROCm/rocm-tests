# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared pieces of the fidelity cases: the node-side output readers, the opt_app result check, the re-judgement of a
failing case whose unprofiled run ran out of device memory, the GPU-process snapshot between runs, the run check of
the measurement cases, and the exit-status and unreadable-output checks every case applies to its runs.

Exit status (``exit_problem`` / ``run_exit`` / ``driver_exit``, the area's one rule ``node_helper.exit_status``): a
profiled run that exits non-zero, is killed by a signal, gives no exit status or hits its time limit is a new finding
(``run_failed``, ``hung``, ``no_exit_status``; tagged known only on that defect's signature), also when its records are
complete; an unprofiled run that fails is the INFRA_ERROR reason. A run the node wrapper stopped for lack of output is
left to the runner's HUNG finding. ``with_problems`` folds these (and ``read_problem``'s) into a case's verdict.

Unreadable output (``read_problem``): record files of a profiled run that the reader could not read are a finding
(``output_unreadable``), never "0 records"; a reader that crashes stops the case (``check``)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import json
import re
import time

import pytest

from tests.common.profiler.node_helper.exit_status import judge_exit
from tests.common.profiler.verdict import BLOCKED, FAIL, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext

DRIVERS = "drivers"
HIPFAIL = re.compile(r"^HIPFAIL .*$", re.M)
OOM = re.compile(r"OutOfMemoryError|HIP out of memory|hipErrorOutOfMemory")
CONTENTION_FRAC = 0.1


def parse_check(out: str) -> dict | None:
    """The JSON result line of fidelity_check.py, None when there is none (the reader crashed or did not start)."""
    try:
        res = json.loads(out.strip().splitlines()[-1]) if out.strip() else None
    except ValueError:
        return None
    return res if isinstance(res, dict) else None


def check(ctx: CaseContext, *args: str, timeout: float = 600.0) -> dict:
    """JSON result of drivers/fidelity_check.py. A reader that printed no result stops the case (pytest.fail with its
    output): an empty result would read as 0 records."""
    out = ctx.tool("fidelity_check.py", *args, timeout=timeout, base=ctx.staged[DRIVERS])
    res = parse_check(out)
    if res is None:
        pytest.fail(f"the fidelity output reader ({args[0] if args else '?'}) printed no result: {tail(out)}")
    return res


def by_pid(ctx: CaseContext, d: str, *kernels: str) -> tuple[dict[str, dict[str, int]], list[str]]:
    """({pid: {kernel substring: count}}, kernel_trace.csv files that could not be read)."""
    r = check(ctx, "by_pid", d, *kernels)
    return dict(r.get("per_pid") or {}), list(r.get("unreadable") or [])


def kernel_totals(per_pid: dict[str, dict[str, int]]) -> dict[str, int]:
    """Counts per kernel substring summed over every process."""
    tot: dict[str, int] = {}
    for counts in per_pid.values():
        for k, v in counts.items():
            tot[k] = tot.get(k, 0) + v
    return tot


def records(ctx: CaseContext, d: str, kernel_like: str | None = None) -> dict:
    return check(ctx, "records", d, *(("--kernel-like", kernel_like) if kernel_like else ()))


def first_file(ctx: CaseContext, d: str, suffix: str) -> str:
    return str(check(ctx, "first", d, suffix).get("path") or "")


def trace_processor(ctx: CaseContext) -> str:
    return str(check(ctx, "trace_processor").get("path") or "")


def pftrace_kernels(ctx: CaseContext, trace: str, pattern: str = "%") -> dict:
    return check(ctx, "pftrace_kernels", trace, pattern)


def hipfail(output: str) -> str:
    """The opt_app HIPFAIL line (a HIP call or launch failed: its kernels did not all run), or ''."""
    m = HIPFAIL.search(output or "")
    return m.group(0).strip() if m else ""


def opt_app_ok(ctx: CaseContext, output: str, label: str, args: Sequence[str] | None = None) -> Verdict | None:
    """None when opt_app's output has no HIPFAIL line. Otherwise, for a profiled run (args given) the same opt_app run
    is repeated without a profiler: INFRA_ERROR when it fails there too, FAIL (new) when it fails only under the
    profiler; for an unprofiled run (no args): INFRA_ERROR."""
    h = hipfail(output)
    if not h:
        return None
    if args is None:
        return Verdict(INFRA_ERROR, reason=f"run {label}: {h}: opt_app's HIP call failed without a profiler")
    rr = ctx.run([ctx.binaries["opt_app"], *args], cwd=ctx.work, timeout=600, label=f"{label}_noprof")
    if rr.rc == 0:
        return Verdict(
            FAIL,
            findings=[Finding(label, "opt_app_hip_call_fails_only_under_the_profiler", h)],
            evidence={"run": label},
        )
    return Verdict(INFRA_ERROR, reason=f"run {label}: {h}: opt_app's HIP call fails without the profiler too")


def oom_rejudge(ctx: CaseContext, v: Verdict, unprofiled_outputs: Sequence[str]) -> Verdict:
    """A FAIL / INFRA_ERROR / INCONCLUSIVE verdict whose unprofiled run ran out of device memory: UNSUPPORTED
    (hardware tier too small) when the GPU was free at the start, INFRA_ERROR (contention) when other processes held
    more than 10% of its memory."""
    if v.status not in (FAIL, INFRA_ERROR, "INCONCLUSIVE") or not any(OOM.search(o or "") for o in unprofiled_outputs):
        return v
    hw = ctx.hw()
    tot, free = float(hw.get("mem_gb") or 0), float(hw.get("mem_free_gb") or 0)
    if tot and (tot - free) / tot > CONTENTION_FRAC:
        return Verdict(
            INFRA_ERROR,
            reason=f"environment contention: the unprofiled run ran out of device memory ({tot} GB, {free} GB free at "
            "the start)",
            evidence=v.evidence,
        )
    return Verdict(
        UNSUPPORTED,
        reason=f"hardware tier too small: the unprofiled run ran out of device memory (gfx {hw.get('gfx')}, "
        f"{tot} GB per GPU)",
        evidence=v.evidence,
    )


def other_gpu_procs(ctx: CaseContext) -> tuple[list[int], str]:
    """(pids, idle_check) of GPU processes on the node now (node-wide; call it while none of the case's runs)."""
    snap = ctx.node.gpu_procs()
    return list(snap.get("pids", [])), str(snap.get("idle_check", ""))


def wait_idle(ctx: CaseContext, max_s: float = 10.0) -> tuple[list[int], str]:
    """Wait up to max_s for other GPU processes to go (a process that just exited can keep its KFD entry for a moment);
    returns what is left and the idle-check state."""
    end = time.monotonic() + max_s
    while True:
        pids, state = other_gpu_procs(ctx)
        if not pids or time.monotonic() >= end:
            return pids, state
        time.sleep(1.0)


def tail(text: str, n: int = 400) -> str:
    return " ".join((text or "").split())[-n:]


def run_problem(label: str, *, profiled: bool, rc: int | None, value=None, need_value: bool = True, why: str = ""):
    """None when one run of a measurement case measured: exit status 0, a number (``value`` not None, with
    *need_value*) and no other problem (*why*, e.g. no output file). Otherwise, for an unprofiled run the reason text
    (the case returns INFRA_ERROR: there is nothing to compare with), for a profiled run a new finding (the profiler
    broke the run or its measurement)."""
    probs = [f"exit status {rc}"] if rc != 0 else []
    if need_value and value is None:
        probs.append("no measurement in its output")
    if why:
        probs.append(why)
    if not probs:
        return None
    if not profiled:
        return f"unprofiled run {label}: " + ", ".join(probs)
    return Finding(label, "profiled_run_not_measured", ", ".join(probs))


def measurement_verdict(problems, *, evidence: dict, metrics: dict, reported=()) -> Verdict:
    """INFRA_ERROR when an unprofiled run did not measure, else FAIL with a finding per profiled run that did not (see
    run_problem), else PASS with the metrics."""
    infra = [p for p in problems if isinstance(p, str)]
    if infra:
        return Verdict(INFRA_ERROR, reason="; ".join(infra), evidence=evidence)
    findings = [p for p in problems if isinstance(p, Finding)]
    return Verdict.from_findings(findings, evidence=evidence, metrics=metrics, reported=list(reported))


def exit_problem(
    label: str,
    rc: int | None,
    *,
    profiled: bool,
    text: str = "",
    timed_out: bool = False,
    stalled: bool = False,
    known: Iterable = (),
    expected: Iterable[int] = (0,),
):
    """None when the run ended as expected (``node_helper.exit_status.judge_exit``); else, like run_problem, the
    INFRA_ERROR reason (unprofiled run) or a Finding (profiled run: ``run_failed``, ``hung``, ``no_exit_status``, with
    the end of its console; known only on that defect's signature). A stalled run (the node wrapper stopped it for lack
    of output) is None here: the runner reports it as HUNG."""
    if stalled:
        return None
    c = judge_exit(rc, profiled=profiled, where=label, text=text, hung=timed_out, known=known, expected=expected)
    if c is None:
        return None
    if not c.profiled:
        return f"unprofiled run {label}: {c.detail}"
    t = tail(text, 240)
    return Finding(c.where, c.check, f"{c.detail}: {t}" if t else c.detail, c.known)


def run_exit(rr, label: str | None = None, *, profiled: bool = True, known: Iterable = (), expected=(0,)):
    """exit_problem of one ctx.run result."""
    return exit_problem(
        label or rr.label,
        rr.rc,
        profiled=profiled,
        text=rr.output,
        timed_out=rr.timed_out,
        stalled=bool(rr.stalled),
        known=known,
        expected=expected,
    )


def driver_exit(r: dict, label: str, *, profiled: bool = True, key: str = "rc", text_key: str = "output", **kw):
    """exit_problem of a node-side driver's result (its ``rc`` and ``output``; no rc = no exit status)."""
    return exit_problem(
        label,
        r.get(key),
        profiled=profiled,
        text=str(r.get(text_key) or ""),
        stalled=bool(r.get("stalled")),
        **kw,
    )


def unreadable(res: dict) -> int:
    """Files (or rocpd queries) a reader result says it could not read: its own ``unreadable`` (count or list) plus
    that of every per-format entry (``records``)."""

    def n(x) -> int:
        return len(x) if isinstance(x, list) else int(x or 0)

    return n(res.get("unreadable")) + sum(n(v.get("unreadable")) for v in res.values() if isinstance(v, dict))


def read_problem(label: str, res: dict, *, profiled: bool = True):
    """None, or (a profiled run's output) a Finding ``output_unreadable`` / (an unprofiled run's) the INFRA_ERROR reason
    when the reader result has unreadable files."""
    k = unreadable(res)
    if not k:
        return None
    files = res.get("unreadable") if isinstance(res.get("unreadable"), list) else []
    detail = f"{k} output file(s) or queries could not be read" + (f": {', '.join(files[:3])}" if files else "")
    return Finding(label, "output_unreadable", detail) if profiled else f"run {label}: {detail}"


def with_problems(v: Verdict, problems) -> Verdict:
    """*v* with the exit-status and unreadable-output problems of its runs (exit_problem, read_problem; None entries
    ignored). An unprofiled failure makes it INFRA_ERROR; a profiled one adds its finding: FAIL whatever *v* was
    (PASS, FAIL, INCONCLUSIVE: a crashed run decides), except INFRA_ERROR, UNSUPPORTED and BLOCKED, which keep their
    status and name the findings in the reason."""
    infra = [p for p in problems if isinstance(p, str)]
    found = [p for p in problems if isinstance(p, Finding)]
    if not infra and not found:
        return v
    if v.status in (INFRA_ERROR, UNSUPPORTED, BLOCKED) or infra:
        reason = "; ".join([*([v.reason] if v.status == INFRA_ERROR and v.reason else []), *infra])
        if v.status in (UNSUPPORTED, BLOCKED) and not infra:
            reason = v.reason
        extra = "; ".join(f"{f.where}: {f.check} {f.detail}" for f in found)
        return Verdict(
            v.status if not infra else INFRA_ERROR,
            reason=f"{reason}; profiled runs: {extra}" if extra else reason,
            reported=v.reported,
            evidence=v.evidence,
            metrics=v.metrics,
        )
    ev = dict(v.evidence)
    if v.status not in (PASS, FAIL):
        ev["verdict_before_exit_check"] = f"{v.status}: {v.reason}"
    return Verdict(
        FAIL,
        reason=v.reason if v.status == FAIL else "",
        findings=[*v.findings, *found],
        reported=v.reported,
        evidence=ev,
        metrics=v.metrics,
        checked=v.checked,
        not_applicable=v.not_applicable,
    )

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared pieces of the fidelity cases: the node-side output readers, the opt_app result check, the re-judgement of a
failing case whose unprofiled run ran out of device memory, the GPU-process snapshot between runs, and the run check of
the measurement cases."""

from __future__ import annotations

from collections.abc import Sequence
import json
import re
import time

from tests.common.profiler.verdict import FAIL, INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext

DRIVERS = "drivers"
HIPFAIL = re.compile(r"^HIPFAIL .*$", re.M)
OOM = re.compile(r"OutOfMemoryError|HIP out of memory|hipErrorOutOfMemory")
CONTENTION_FRAC = 0.1


def check(ctx: CaseContext, *args: str, timeout: float = 600.0) -> dict:
    """JSON result of drivers/fidelity_check.py (``{}`` when it printed nothing usable)."""
    out = ctx.tool("fidelity_check.py", *args, timeout=timeout, base=ctx.staged[DRIVERS])
    try:
        return json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
    except ValueError:
        return {}


def by_pid(ctx: CaseContext, d: str, *kernels: str) -> dict[str, dict[str, int]]:
    return check(ctx, "by_pid", d, *kernels)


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

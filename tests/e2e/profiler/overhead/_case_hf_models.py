# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Real Hugging Face models under the profiler (drivers/hf_bench.py).

A BERT sequence-classification fine-tune (ROCM_TEST_PROFILER_HF_BERT, default bert-base-uncased, 20 timed steps) and a
Llama-class causal-LM fine-tune (ROCM_TEST_PROFILER_HF_LLAMA, default TinyLlama-1.1B, bf16, 10 timed steps) on synthetic
tokens. Per model, the area's rounds (``_rounds.run_rounds``): one discarded unprofiled warm-up run, then at least 3
rounds (ROCM_TEST_PROFILER_REPEATS raises the minimum) of an unprofiled, a ``--kernel-trace`` and a ``--sys-trace`` run
(default output, per process) in a seeded random order per round, up to 5 while an interval straddles its limit; each
run limited to 1,200 s. A run's value is the median of its timed steps (each step reads its loss, so it ends
synchronized); intervals are Student-t intervals on the paired per-round ratios (``_rounds``).
Oracle: every run finishes with finite losses; every traced run has kernel records inside its timed steps (the driver's
CLOCK_BOOTTIME span) and none holds fewer than 98% of the model's median traced run (the same steps every run); kernel
trace within 5% and system trace within 15% of unprofiled: PASS when the interval's upper end is within the limit, FAIL
when its lower end is above it, else INCONCLUSIVE. Start-up and finalization per mode are reported apart from the steady
state. Needs PyTorch with transformers and the checkpoints at their pinned revisions in the node's Hugging Face cache,
read offline only (``_hf``; ROCM_TEST_PROFILER_HF_HUB names the cache; a model variable takes its revision from
``<variable>_REVISION``): when they are not cached the case is BLOCKED with the pre-fetch command; a checkpoint that an
unprofiled (or warm-up) run still cannot load skips the case.
Any other failed unprofiled run is INFRA_ERROR; a profiled run that exits non-zero is ``run_failed``. The Llama-class
model's system trace over 15% is the known per-API-call cost of system trace (``sys_trace_api_cost``) and its kernel
trace over 5% the known per-dispatch cost of kernel tracing (``kernel_trace_dispatch_cost``), those two rules only.
"""

from __future__ import annotations

import re

from tests.common.profiler.verdict import UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler import _hf, _rounds as rounds
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    control_failed,
    drivers,
    exit_finding,
    field,
    first_line,
    kernel_loss,
    med,
    phase_report,
    phases,
    torch_check,
    window_records,
)

MODELS = ("bert", "llama")
MODES = ("none", "kernel", "sys")
LIMITS = {"kernel": 5.0, "sys": 15.0}
# comparison -> the known defect its excess is (that rule only)
RULE_KNOWN = {"llama_sys": "sys_trace_api_cost", "llama_kernel": "kernel_trace_dispatch_cost"}
CHECKPOINT_MISSING = re.compile(r"OSError|HTTPError|not a valid model|couldn.t connect")


def model_env() -> dict[str, str]:
    """The driver's model, revision and offline cache variables."""
    env = _hf.offline_env()
    for model, dst in ((_hf.BERT, "PROFILER_TEST_HF_BERT"), (_hf.TINYLLAMA, "PROFILER_TEST_HF_LLAMA")):
        name, rev = model.resolve()
        env[dst] = name
        if rev:
            env[f"{dst}_REVISION"] = rev
    return env


def valid(j: dict) -> bool:
    """The run printed its result line with finite losses."""
    return bool(j["line"]) and field(j["line"], "loss_finite") == "True"


def judge(jobs: list[dict]) -> Verdict:
    """jobs: {"model", "mode", "round", "rc", "line", "rate", "steps", "kernels" (traced: records in the timed steps),
    "startup_s", "finalize_s"}."""
    ev: dict = {}
    bad: list[Finding] = []
    comps: dict[str, dict] = {}
    reported: list[str] = []
    for m in sorted({j["model"] for j in jobs}):
        mj = [j for j in jobs if j["model"] == m]
        ctl = control_failed(mj, ok=valid, where=lambda j: f"{j['model']}_{j['mode']}_run{j['round']}")
        if ctl is not None:
            return ctl
        for j in mj:
            where = f"{m}_{j['mode']}_run{j['round']}"
            f = exit_finding(j["rc"], where)
            if f is not None:
                bad.append(f)
            elif not valid(j):
                bad.append(Finding(where, "run_failed", f"exit 0, loss_finite={field(j['line'], 'loss_finite')}"))
        krec = {f"{j['mode']}_run{j['round']}": j.get("kernels") for j in mj if j["mode"] != "none"}
        bad += [Finding(m, "kernel_records", p) for p in kernel_loss(krec)]
        ev[f"{m}_kernel_records"] = krec
        ev[f"{m}_samples_per_s"] = med(j["rate"] for j in mj if j["mode"] == "none" and j["rc"] == 0)
        for mode, lim in LIMITS.items():
            comps[f"{m}_{mode}"] = rounds.evaluate(mj, "none", mode, "", lim, steps_key="steps")
            if f"{m}_{mode}" in RULE_KNOWN:
                comps[f"{m}_{mode}"]["known"] = RULE_KNOWN[f"{m}_{mode}"]
        pev, rep = phase_report(mj, MODES)
        ev.update({f"{m}_{k}": x for k, x in pev.items()})
        reported += [f"{m} {x}" for x in rep]
    v = rounds.conclude(bad, comps, evidence_=ev, reported=reported)
    if v.status in ("PASS", "FAIL"):
        v.mark_checked(*(key for name, key in RULE_KNOWN.items() if name in comps))
    return v


def run(ctx: CaseContext) -> Verdict:
    bad = torch_check(ctx, "import transformers", "transformers")
    if bad:
        return bad
    script = drivers(ctx, "hf_bench.py")
    env = model_env()
    alljobs: list[dict] = []
    missing: list[str] = []
    for m in MODELS:

        def one(mode: str, r: int, m: str = m) -> dict | None:
            if missing:
                return None
            out = ctx.path(f"t_{m}_{mode}_{r}")
            pre = [] if mode == "none" else [ctx.rocprofv3, f"--{mode}-trace", "-d", f"{out}/%pid%", "-o", "run", "--"]
            rr = ctx.run(
                [*pre, ctx.torch_python, script, m], cwd=ctx.work, timeout=1200, env=env, label=f"{m}_{mode}_{r}"
            )
            line = first_line(rr.output, "HF ")
            if mode == "none" and not line and CHECKPOINT_MISSING.search(rr.output):
                missing.append(m)  # unprofiled and warm-up runs only: a profiled run's OSError is a failure
            win = window_records(ctx, out, line) if mode != "none" else {}
            ctx.rm(out)
            k = max((c.get("kernel", 0) for c in win.values()), default=0) if mode != "none" else None
            ctx.log(f"{m} {mode} round {r}: rc={rr.rc} kernel_records={k} {line[:300]}")
            if r == 0:
                return None
            return {
                "model": m,
                "mode": mode,
                "round": r,
                "rc": rr.rc,
                "line": line,
                "kernels": k,
                "rate": field(line, "samples_per_s"),
                "steps": field(line, "steps_ms"),
                **phases(line, rr.duration),
            }

        jobs, _ = rounds.run_rounds(
            ctx.log, MODES, one, judge, warmup=("none",), tag=f"{m}:", min_rounds=max(rounds.MIN_ROUNDS, repeats(3))
        )
        if missing:
            return Verdict(
                UNSUPPORTED, reason=f"checkpoint not available for {missing[0]} (Hugging Face cache or network)"
            )
        alljobs += jobs
    return judge(alljobs)

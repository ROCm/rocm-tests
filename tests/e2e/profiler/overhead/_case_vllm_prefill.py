# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""vLLM prefill of long prompts under kernel trace (drivers/vllm_prefill.py).

Time to first token for 8 distinct prompts of about 8K tokens (prefix cache off), without a profiler and under
``rocprofv3 --kernel-trace`` (per-process output). Profiled runs use the environment's queue path and, when the
environment turns the inline path off (ROCPROFILER_QUEUE_INTERPOSITION=0, as some framework images set), also the inline
path (variable removed); each number names its path. The area's rounds (``_rounds.run_rounds``): one discarded
unprofiled warm-up run, then at least 3 rounds of every mode in a seeded random order per round, up to 5 while an
interval straddles its limit. Each run is limited to 1,200 s, runs in its own process group (the engine core is killed
with it) and starts only when no other process holds memory or queues on the GPU under test (else INFRA_ERROR). Model:
ROCM_TEST_PROFILER_VLLM_MODEL (default Qwen/Qwen2.5-0.5B-Instruct at its pinned revision; an override takes
ROCM_TEST_PROFILER_VLLM_MODEL_REVISION), read offline only from the node's Hugging Face cache (``_hf``; not cached:
BLOCKED with the pre-fetch command).
Oracle: time to first token within 5% on every path: PASS when the upper end of the paired interval is within it,
FAIL when its lower end is above it, else INCONCLUSIVE; a path whose runs wrote no kernel records is not judged on time
and fails. When the environment turns the inline path off, the extra inline run is reported, not judged. Fewer than 3
unprofiled prefill times: INFRA_ERROR.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler import _hf, _rounds as rounds
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    busy_pids,
    drivers,
    field,
    first_line,
    hf_env,
    med,
    nums,
    qi_env,
    qi_inline_item,
    qi_label,
    qi_mode,
    qi_off,
    qi_paths,
    qi_reported,
    qi_unset,
    records,
    torch_check,
)

LIMIT = 5.0


def vllm_env() -> dict[str, str]:
    """The driver's model, revision and offline cache variables."""
    name, rev = _hf.VLLM_SMALL.resolve()
    env = {**hf_env(), **_hf.offline_env(), "PROFILER_TEST_VLLM_MODEL": name}
    if rev:
        env["PROFILER_TEST_VLLM_REVISION"] = rev
    return env


def judge(jobs: list[dict], ev: dict, qi: str = "unset") -> Verdict:
    """jobs: {"mode" (none, kernel, kernel_inline), "round", "rc", "seconds", "kernels" (profiled)}."""
    a = nums(j["seconds"] for j in jobs if j["mode"] == "none")
    if len(a) < rounds.MIN_ROUNDS:
        return Verdict(INFRA_ERROR, reason=f"{len(a)} unprofiled prefill times (model missing?)", evidence=ev)
    ev = dict(ev, prefill_s=med(a), limit_pct=LIMIT)
    modes = sorted({j["mode"] for j in jobs} - {"none"})
    findings = [
        Finding(f"{j['mode']}_{j['round']}", "run_failed", f"rc={j['rc']}")
        for j in jobs
        if j["mode"] != "none" and (j["rc"] != 0 or not nums([j["seconds"]]))
    ]
    comps: dict[str, dict] = {}
    reported: list[str] = []
    for m in modes:
        ks = [j.get("kernels") for j in jobs if j["mode"] == m]
        ev[f"{m}_kernel_records"] = ks
        if 0 in ks or None in ks:
            findings.append(Finding(m, "no_kernel_records_under_kernel_trace", f"kernel records per run {ks}"))
            continue
        lim = None if (qi_off(qi) and qi_inline_item(m)) else LIMIT
        c = rounds.evaluate(jobs, "none", m, "seconds", lim)
        if lim is None:
            ev.update(rounds.evidence(m, c))
            reported.append(
                f"{m}: {c['text']} on the inline path, which this environment turns off "
                f"(ROCPROFILER_QUEUE_INTERPOSITION={qi}); reported, not judged"
            )
        else:
            comps[m] = c
    findings, rep = qi_reported(findings, qi)
    return rounds.conclude(findings, comps, evidence_=ev, metrics={"prefill_s": med(a)}, reported=reported + rep)


def run(ctx: CaseContext) -> Verdict:
    bad = torch_check(ctx, "import vllm", "vllm")
    if bad:
        return bad
    qi = qi_env(ctx)
    script = drivers(ctx, "vllm_prefill.py")
    env = vllm_env()
    ev: dict = {"queue_interposition_env": qi}
    paths = {"none": None, **{qi_mode("kernel", q): q for q in qi_paths(qi)}}
    for m, q in paths.items():
        if q:
            ev[f"queue_path_{m}"] = qi_label(q, qi)

    def one(m: str, r: int) -> dict:
        q = paths[m]
        busy = busy_pids(ctx, 60)
        if busy:
            raise RuntimeError(f"other processes on the GPU under test: {busy}")
        out = ctx.path(f"t_{m}_{r}")
        pre = [] if q is None else [ctx.rocprofv3, "--kernel-trace", "-d", f"{out}/%pid%", "--"]
        rr = ctx.run(
            [*pre, ctx.torch_python, script],
            cwd=ctx.work,
            timeout=1200,
            env=env,
            unset=qi_unset(q or ""),
            label=f"{m}_{r}",
        )
        sec = field(first_line(rr.output, "PREFILL "), "seconds")
        k = int(records(ctx, "trace_kernels", out).get("kernels", 0)) if q is not None else None
        ctx.rm(out)
        ctx.log(f"mode={m} round={r} rc={rr.rc} seconds={sec} kernel_records={k}")
        return {"mode": m, "round": r, "rc": rr.rc, "seconds": sec, "kernels": k}

    try:
        _, v = rounds.run_rounds(
            ctx.log, tuple(paths), one, lambda js: judge(js, ev, qi), warmup=("none",), tag="prefill"
        )
    except RuntimeError as e:
        return Verdict(INFRA_ERROR, reason=str(e), evidence=ev)
    return v

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""vLLM offline serving throughput with HIP graphs on and off under kernel trace (drivers/vllm_serve.py).

Small model on one GPU (ROCM_TEST_PROFILER_VLLM_MODEL, pinned and offline as in the prefill case, ``_hf``), generated
tokens per second. Per graph mode (graphs, eager), the
area's rounds (``_rounds.run_rounds``): one discarded unprofiled warm-up run, then at least 3 rounds
(ROCM_TEST_PROFILER_REPEATS raises the minimum) of an unprofiled run and a ``rocprofv3 --kernel-trace`` run (per-process
output) on each queue path in a seeded random order per round, up to 5 while an interval straddles its limit: the
environment's queue path, and the inline path too when the environment turns it off (ROCPROFILER_QUEUE_INTERPOSITION=0);
each number names its path. Each run is limited to 1,200 s, has its own process group (killed with whatever is left when
it ends) and starts only when no other process holds memory or queues on the GPU under test (else INFRA_ERROR). Oracle:
every profiled run exits 0 (an unprofiled run that fails is INFRA_ERROR); throughput under kernel trace within 5% of
unprofiled (rate metric: unprofiled / profiled - 1) in both graph modes on every path: PASS when the upper end of the
paired interval is within it, FAIL when its lower end is above it, else INCONCLUSIVE. A profiled mode whose runs wrote
no kernel records measured an untraced program: not judged on throughput, and the case fails. When the environment turns
the inline path off, the extra inline run is reported, not judged.
"""

from __future__ import annotations

from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict
from tests.e2e.profiler import _rounds as rounds
from tests.e2e.profiler._constants import repeats
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._case_vllm_prefill import vllm_env
from tests.e2e.profiler.overhead._util import (
    busy_pids,
    drivers,
    field,
    first_line,
    med,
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
GRAPHS = ("graphs", "eager")


def judge(jobs: list[dict], ev: dict, qi: str = "unset") -> Verdict:
    """jobs: {"graphs" (graphs|eager), "mode" (none, kernel, kernel_inline), "round", "rc", "tps", "kernels"}. A
    profiled run that exits non-zero is a finding (it prints no result and would otherwise drop out)."""
    ev = dict(ev)
    findings: list[Finding] = []
    comps: dict[str, dict] = {}
    reported: list[str] = []
    for g in GRAPHS:
        gj = [j for j in jobs if j["graphs"] == g]
        if not gj:
            continue
        ev[f"{g}_none"] = med(j["tps"] for j in gj if j["mode"] == "none" and j["rc"] == 0)
        for m in sorted({j["mode"] for j in gj} - {"none"}):
            mj = [j for j in gj if j["mode"] == m]
            findings += [Finding(f"{m}_{g}_{j['round']}", "run_failed", f"rc={j['rc']}") for j in mj if j["rc"] != 0]
            ks = [j.get("kernels") for j in mj if j["rc"] == 0]
            ev[f"{g}_{m}_kernel_records"] = ks
            if 0 in ks:
                findings.append(Finding(f"{g}_{m}", "no_kernel_records_under_kernel_trace", f"records per run {ks}"))
                continue
            lim = None if (qi_off(qi) and qi_inline_item(m)) else LIMIT
            c = rounds.evaluate(gj, "none", m, "tps", lim, kind="rate")
            ev[f"{g}_{m}"] = c["prof"]
            if lim is None:
                ev.update(rounds.evidence(f"{g}_{m}", c))
                reported.append(
                    f"{g}_{m}: {c['text']} on the inline path, which this environment turns off "
                    f"(ROCPROFILER_QUEUE_INTERPOSITION={qi}); reported, not judged"
                )
            else:
                comps[f"{g}_{m}"] = c
    findings, rep = qi_reported(findings, qi)
    return rounds.conclude(findings, comps, evidence_=ev, reported=reported + rep)


def run(ctx: CaseContext) -> Verdict:
    bad = torch_check(ctx, "import vllm", "vllm")
    if bad:
        return bad
    qi = qi_env(ctx)
    script = drivers(ctx, "vllm_serve.py")
    env = vllm_env()
    ev: dict = {"queue_interposition_env": qi, "queue_path_kernel": qi_label("image", qi), "limit_pct": LIMIT}
    paths = {"none": None, **{qi_mode("kernel", q): q for q in qi_paths(qi)}}
    if "kernel_inline" in paths:
        ev["queue_path_kernel_inline"] = "inline"
    alljobs: list[dict] = []
    try:
        for g in GRAPHS:

            def one(m: str, r: int, g: str = g) -> dict:
                q = paths[m]
                busy = busy_pids(ctx, 60)
                if busy:
                    raise RuntimeError(f"other processes on the GPU under test: {busy}")
                out = ctx.path(f"t_{g}_{m}_{r}")
                pre = [] if q is None else [ctx.rocprofv3, "--kernel-trace", "-d", f"{out}/%pid%", "--"]
                rr = ctx.run(
                    [*pre, ctx.torch_python, script, g],
                    cwd=ctx.work,
                    timeout=1200,
                    env=env,
                    unset=qi_unset(q or ""),
                    label=f"{m}_{g}_{r}",
                )
                if rr.rc != 0 and q is None:
                    raise RuntimeError(f"the unprofiled run none_{g}_{r} failed (rc {rr.rc})")
                tps = field(first_line(rr.output, "SERVE "), "tokens_per_s")
                k = int(records(ctx, "trace_kernels", out).get("kernels", 0)) if q is not None else None
                ctx.rm(out)
                ctx.log(f"{g} mode={m} round={r} rc={rr.rc} tokens_per_s={tps} kernel_records={k}")
                return {"graphs": g, "mode": m, "round": r, "rc": rr.rc, "tps": tps, "kernels": k}

            jobs, _ = rounds.run_rounds(
                ctx.log,
                tuple(paths),
                one,
                lambda js: judge(js, ev, qi),
                warmup=("none",),
                tag=f"{g}:",
                min_rounds=max(rounds.MIN_ROUNDS, repeats(3)),
            )
            alljobs += jobs
    except RuntimeError as e:
        return Verdict(INFRA_ERROR, reason=str(e), evidence=ev)
    return judge(alljobs, ev, qi)

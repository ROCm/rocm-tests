# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Long pre-training run with periodic profiling windows (heavy: 8 hours by default, 2 to 8 GPUs).

workloads/llm_soak.py (a 7B model built from its config, FSDP2) on every GPU (up to 8) for ROCM_TEST_PROFILER_SOAK_HOURS
(default 8), every rank under rocprofv3 --kernel-trace --marker-trace --selected-regions. Every
ROCM_TEST_PROFILER_WINDOW_EVERY steps (default 1,000) a torch.profiler window (5 steps) and, half a period later, a
ROCTx window (5 steps, the only time rocprofv3 records). Model: ROCM_TEST_PROFILER_FSDP_MODEL (default Qwen/Qwen2-7B,
config only, no weights; pinned revision, read offline only, ``_hf``; not cached: BLOCKED with the pre-fetch command).
Oracle: the run finishes with a finite loss and no hang; every window is reported; each torch.profiler window wrote a
trace file (its GPU kernels are reported only: torch.profiler inside rocprofv3 records none, a known registration defect
another case checks); rocprofv3 wrote kernel records for every rank; the area's window rules (``_rounds``) against the
job's own 40 steps before each window (one job: no unprofiled run): recovery (steps after the window until the rolling
median of 5 steps is within 1% of them) at most 3 steps, median over the windows (the number of windows over 3 steps is
reported), and the start/stop stall (the slower of the window's first and last step minus the steps before it) at most
one such step, median over the windows; the run lasts its whole length (a run that ends early or is stopped at its time
limit fails); the last hour's step time (outside windows) within 1% of the first hour's, judged only when the counted
steps span at least MIN_SPAN_S (2 h), so that the two hours do not overlap (a shorter run, ROCM_TEST_PROFILER_SOAK_HOURS
below 2, is INCONCLUSIVE when nothing else failed); rank 0 host memory grows by less than 100 MB per window. In-window
cost, trace size per window and memory are reported. Needs at least 100 GB of GPU memory over the GPUs used.
"""

from __future__ import annotations

import math
import os
import statistics as st

from tests.common.profiler.verdict import INCONCLUSIVE, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler import _hf, _rounds as rounds
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import drive, fnum, gpus, kv, no_result, torch_precondition

MIN_EVERY = 130  # the ROCTx window's 60-step report delay must end before the next torch.profiler window opens
MIN_SPAN_S = 7200  # the first and the last hour must not overlap
SLACK_S = 300


def summarize(win_lines: list[str], soak_lines: list[str]) -> dict:
    """The soak summary from rank 0's WIN and SOAK lines."""
    w = [kv(x) for x in win_lines]
    s = [kv(x) for x in soak_lines]
    if not s or not w:
        return {"soak_line": len(s), "windows": 0}
    s0 = s[0]
    rec = [100 * (float(x["post_ms"]) / float(x["pre_ms"]) - 1) for x in w]
    big = 10**6
    steps = []
    stalls = []
    for x in w:
        pre, post, inn = float(x["pre_ms"]), rounds.steps_of(x.get("post_steps")), rounds.steps_of(x.get("in_steps"))
        r = rounds.recovery_steps(post, [pre] * len(post), 0) if post else None
        steps.append(big if r is None else r)
        if inn:
            stalls.append(max(inn[0], inn[-1]) - pre)
    pre_med = st.median(float(x["pre_ms"]) for x in w)
    inside = {
        k: [100 * (float(x["in_ms"]) / float(x["pre_ms"]) - 1) for x in w if x["kind"] == k] for k in ("tprof", "roctx")
    }
    tb = [int(x["trace_bytes"]) for x in w if x["kind"] == "tprof"]
    rss = [int(x["rss_mb"]) for x in w]
    return {
        "soak_line": 1,
        "steps": s0.get("steps"),
        "seconds": s0.get("seconds"),
        "windows": len(w),
        "finite": s0.get("finite"),
        "worst_recovery_pct": round(max(rec), 2),
        "recovery_steps_median": st.median(steps) if steps else big,
        "slow_recoveries": sum(1 for r in steps if r > rounds.RECOVERY_STEPS),
        "stall_ms_median": round(st.median(stalls), 1) if stalls else -1.0,
        "pre_ms_median": round(pre_med, 1),
        "tprof_inside_pct": round(st.median(inside["tprof"]), 1) if inside["tprof"] else -1,
        "roctx_inside_pct": round(st.median(inside["roctx"]), 1) if inside["roctx"] else -1,
        "tprof_windows_without_trace": sum(1 for b in tb if b <= 0),
        "tprof_trace_bytes_median": int(st.median(tb)) if tb else 0,
        "span_s": float(s0.get("span_s") or 0),
        "drift_pct": round(100 * (float(s0["last_hour_ms"]) / float(s0["first_hour_ms"]) - 1), 2),
        "rss_mb_first": rss[0],
        "rss_mb_last": rss[-1],
        "rss_growth_mb_per_window": round((rss[-1] - rss[0]) / max(1, len(rss) - 1), 1),
    }


def judge(res: dict, n: int, want_s: float = 0.0) -> Verdict:  # noqa: C901 - the soak's checks, as listed
    sm = summarize(res.get("win", []), res.get("soak", []))
    tr = kv(res.get("traces"))
    ev = {
        "world": n,
        "rc": res.get("rc"),
        "ranks_with_kernels": res.get("ranks_with_kernels"),
        "first_tprof_window_gpu_kernels": tr.get("kernels"),
        "tprof_unreadable_files": tr.get("unreadable"),
        **sm,
    }
    if sm.get("soak_line") != 1:
        return Verdict.from_findings([Finding("soak", "no_soak_summary", f"rc {res.get('rc')}")], evidence=ev)
    bad = []
    if res.get("rc") != 0:
        bad.append(Finding("soak", f"exit_{res.get('rc')}", "torchrun job failed or was stopped at its time limit"))
    secs = float(sm.get("seconds") or 0)
    if want_s and secs < want_s - SLACK_S:
        bad.append(Finding("soak", "soak_ended_early", f"after {secs / 3600:.2f} h of {want_s / 3600:.2f} h"))
    if sm.get("finite") != "True":
        bad.append(Finding("soak", "loss_not_finite", str(sm.get("finite"))))
    if (res.get("ranks_with_kernels") or 0) < n:
        bad.append(Finding("rocprofv3", "records_from_too_few_ranks", f"{res.get('ranks_with_kernels')} of {n}"))
    if sm["tprof_windows_without_trace"]:
        bad.append(Finding("tprof", "windows_without_trace", str(sm["tprof_windows_without_trace"])))
    if sm["recovery_steps_median"] > rounds.RECOVERY_STEPS:
        bad.append(
            Finding(
                "windows",
                "slow_recovery",
                f"median {sm['recovery_steps_median']} steps over {sm['windows']} windows (limit "
                f"{rounds.RECOVERY_STEPS}); {sm['slow_recoveries']} windows over 3 steps",
            )
        )
    if sm["stall_ms_median"] > sm["pre_ms_median"]:
        bad.append(
            Finding(
                "windows", "start_stop_stall", f"median {sm['stall_ms_median']} ms over a {sm['pre_ms_median']} ms step"
            )
        )
    short = sm["span_s"] < MIN_SPAN_S or not math.isfinite(sm["drift_pct"])
    if not short and not sm["drift_pct"] <= 1:
        bad.append(Finding("soak", "residual_slowdown", f"{sm['drift_pct']}%"))
    if not sm["rss_growth_mb_per_window"] < 100:
        bad.append(Finding("soak", "host_memory_growth", f"{sm['rss_growth_mb_per_window']} MB per window"))
    metrics = {
        k: float(sm[k])
        for k in ("worst_recovery_pct", "drift_pct", "rss_growth_mb_per_window")
        if math.isfinite(float(sm[k]))
    }
    if bad:
        return Verdict.from_findings(bad, evidence=ev, metrics=metrics)
    if short:
        why = f"counted steps span {sm['span_s'] / 3600:.2f} h, below {MIN_SPAN_S / 3600:g} h: drift not judged"
        return Verdict(INCONCLUSIVE, reason=why, evidence=ev, metrics=metrics)
    return Verdict(PASS, evidence=ev, metrics=metrics)


def run(ctx: CaseContext) -> Verdict:
    v = torch_precondition(ctx, "import transformers; from torch.distributed.fsdp import fully_shard")
    if v:
        return v
    g = gpus(ctx)
    n = min(len(g), 8)
    mem = fnum(ctx.hw().get("mem_gb")) or 0.0
    if n < 2 or mem * n < 100:
        return Verdict(
            UNSUPPORTED,
            reason=f"hardware tier too small: needs 2 GPUs and 100 GB over them (gpus={n}, " f"{mem} GB per GPU)",
        )
    hours = float(os.environ.get("ROCM_TEST_PROFILER_SOAK_HOURS") or 8)
    every = int(os.environ.get("ROCM_TEST_PROFILER_WINDOW_EVERY") or 1000)
    if every < MIN_EVERY:
        return Verdict(
            INFRA_ERROR,
            reason=f"ROCM_TEST_PROFILER_WINDOW_EVERY={every} is below {MIN_EVERY} steps: each "
            "window is reported 60 steps after it ends, and the run ends only when none is pending",
        )
    model, rev = _hf.FSDP_CONFIG.resolve()
    spec = {
        "python": ctx.torch_python,
        "workloads": ctx.staged["workloads"],
        "ranks": n,
        "seconds": int(hours * 3600),
        "model": model,
        "hf_env": {**_hf.offline_env(), **({"PROFILER_TEST_HF_REVISION": rev} if rev else {})},
        "every": every,
    }
    res, tail = drive(ctx, "training_soak.py", spec, timeout=hours * 3600 + 7200)
    if res is None:
        return no_result("training_soak.py", tail)
    return judge(res, n, hours * 3600)

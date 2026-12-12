# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Attach and detach cycles on a running vLLM server under load (heavy, 2 GPUs or more; root or passwordless sudo).

Model ROCM_TEST_PROFILER_VLLM_ATTACH_MODEL (default Qwen/Qwen2-7B-Instruct, must be in the Hugging Face cache;
ROCM_TEST_PROFILER_HF_HUB names another cache) with tensor parallel 2 (ROCM_TEST_PROFILER_VLLM_TP overrides), streaming
load at concurrency 32. An unprofiled server gives the baseline (two 60 s rounds, the spread). A second server starts
with ROCP_TOOL_ATTACH=1: a 60 s round attach-ready but idle; ROCM_TEST_PROFILER_ATTACH_CYCLES (default 20) captures with
rocprofv3 --attach <server pid> (children included) --attach-duration-msec 30000 --kernel-trace, each under a 30 s load
round; then a 60 s round after the last detach. Then rocprof-sys-attach captures 30 s on each GPU process of the server.
Oracle: no request errors; every rocprofv3 capture exits 0 and has kernel records from at least TP worker processes;
every rocprof-sys-attach capture has kernels; decode latency (ITL p50) attach-ready-idle and after the cycles within 1%
of the baseline (INCONCLUSIVE within the baseline spread). The GPU processes that run rocprofiler-register's attach
thread, throughput during captures, capture wall time and memory growth per cycle are reported. ROCP_TOOL_ATTACH=1 puts
every queue of the server on the queue-replacement path from start-up (recorded).
"""

from __future__ import annotations

import math
import os

from tests.common.profiler.command import join
from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import INCONCLUSIVE, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import checked, drive, fnum, gpus, kv, no_result, torch_precondition
from tests.e2e.profiler.perturbation._vllm_ctl import vllm_setup


def win_eval(limit: float, a, b, value) -> dict:
    """pct = 100 * (value / mean(base) - 1), spread = 100 * |a - b| / mean(base); state ok (pct <= limit), band
    (pct <= limit + spread) or over. A missing or non-positive time cannot be judged: state band, invalid."""
    x = [fnum(a), fnum(b), fnum(value)]
    if any(y is None or not math.isfinite(y) or y <= 0 for y in x):
        return {"pct": None, "spread": None, "state": "band", "invalid": True}
    m = (x[0] + x[1]) / 2
    pct, sp = 100 * (x[2] / m - 1), 100 * abs(x[0] - x[1]) / m
    return {
        "pct": round(pct, 2),
        "spread": round(sp, 2),
        "state": "ok" if pct <= limit else "band" if pct <= limit + sp else "over",
    }


def judge(res: dict, tp: int) -> Verdict:
    if res.get("server_failed") == "none":
        return Verdict(INFRA_ERROR, reason="the unprofiled server did not start")
    rounds = {k: kv(x) for k, x in (res.get("rounds") or {}).items()}
    ev: dict = {
        "tp": tp,
        "gpu_processes": res.get("gpu_processes"),
        "with_attach_thread": res.get("with_attach_thread"),
        "base_itl_p50_ms": [rounds.get(k, {}).get("itl_p50_ms") for k in ("base1", "base2")],
    }
    if res.get("server_failed") == "ready":
        return Verdict.from_findings(
            [Finding("ready", "attach_ready_server_did_not_start", "see ready_server.log")], evidence=ev
        )
    bad = [
        Finding(k, "request_errors", f"{r.get('errors')} errors") for k, r in rounds.items() if r.get("errors") != "0"
    ]
    caps = res.get("caps", [])
    for i, c in enumerate(caps, 1):
        if kv(c.get("load")).get("errors") != "0":
            bad.append(Finding(f"cap{i}", "request_errors", f"{kv(c.get('load')).get('errors')} errors"))
    incomplete = [
        i for i, c in enumerate(caps, 1) if not (c.get("rc") == 0 and (c.get("workers_with_kernels") or 0) >= tp)
    ]
    sysk = res.get("sys", [])
    sysbad = [x for x in sysk if not (x.get("rc") == 0 and (x.get("kernels") or 0) > 0)]
    m0, m1 = res.get("mem0") or 0, res.get("mem1") or 0
    ev.update(
        captures_incomplete=len(incomplete),
        capture_rc=[c.get("rc") for c in caps],
        capture_workers_with_kernels=[c.get("workers_with_kernels") for c in caps],
        capture_wall_s=[c.get("wall_s") for c in caps],
        rocprof_sys_attach=sysk,
        rss_growth_mb_per_cycle=round((m1 - m0) / max(1, len(caps)), 1),
    )
    if incomplete:
        bad.append(
            Finding(
                "rocprofv3_attach",
                "incomplete_captures",
                f"captures {incomplete}: exit code or no worker " "records",
                "attach_skipped_in_pytorch_processes",
            )
        )
    if sysbad or not sysk:
        bad.append(
            Finding(
                "rocprof_sys_attach",
                "failures",
                f"{len(sysbad)} of {len(sysk)} captures without kernels",
                "rocprof_sys_attach_vllm_workers" if sysk else None,
            )
        )
    if bad:
        return Verdict.from_findings(bad, evidence=ev)
    b1, b2 = rounds.get("base1", {}).get("itl_p50_ms"), rounds.get("base2", {}).get("itl_p50_ms")
    states = {k: win_eval(1, b1, b2, rounds.get(k, {}).get("itl_p50_ms")) for k in ("idle", "after")}
    ev.update({f"{k}_itl_overhead_pct": s["pct"] for k, s in states.items()}, itl_spread_pct=states["idle"]["spread"])
    over = [f"{k}_itl_{s['pct']}pct" for k, s in states.items() if s["state"] == "over"]
    if over:
        return Verdict.from_findings([Finding("itl", "decode_latency_over_limit", ",".join(over))], evidence=ev)
    invalid = [k for k, s in states.items() if s.get("invalid")]
    if invalid:
        return Verdict(INCONCLUSIVE, reason=f"not judged: missing or invalid ITL ({','.join(invalid)})", evidence=ev)
    band = [k for k, s in states.items() if s["state"] == "band"]
    if band:
        return Verdict(INCONCLUSIVE, reason=f"ITL within the baseline spread ({','.join(band)})", evidence=ev)
    return Verdict(PASS, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    v = torch_precondition(ctx, "import vllm, aiohttp")
    if v:
        return v
    require_root_or_sudo(ctx.facts(), "rocprofv3 --attach and rocprof-sys-attach run as root")
    g = gpus(ctx)
    model = os.environ.get("ROCM_TEST_PROFILER_VLLM_ATTACH_MODEL") or "Qwen/Qwen2-7B-Instruct"
    setup = vllm_setup(ctx, model, len(g), mx=2, util=0.8, min_gpus=2)
    if isinstance(setup, Verdict):
        return setup
    if not ctx.sh(f"test -x {join([setup['path_prepend'] + '/rocprof-sys-attach'])}").ok:
        return Verdict(
            UNSUPPORTED, reason="rocprof-sys-attach not found (ROCM_TEST_PROFILER_ROCPROF_SYS_DIR names an install)"
        )
    spec = {
        **setup,
        "workloads": ctx.staged["workloads"],
        "cycles": int(os.environ.get("ROCM_TEST_PROFILER_ATTACH_CYCLES") or 20),
        "port": int(os.environ.get("ROCM_TEST_PROFILER_VLLM_PORT") or 18400),
    }
    res, tail = drive(ctx, "vllm_attach_cycles.py", spec, timeout=10800)
    if res is None:
        return no_result("vllm_attach_cycles.py", tail)
    return checked(judge(res, setup["tp"]), "attach_skipped_in_pytorch_processes", "rocprof_sys_attach_vllm_workers")

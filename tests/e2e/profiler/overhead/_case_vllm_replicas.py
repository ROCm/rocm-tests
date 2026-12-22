# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Independent single-GPU vLLM replicas, one per GPU (up to 8), behind a client-side round-robin router with a
coding-trace-like load (short outputs, drivers/vllm_replica_load.py).

Model ROCM_TEST_PROFILER_VLLM_REPLICA_MODEL (default Qwen/Qwen2-7B-Instruct, the 7-8B class; pinned revision, read
offline only from the node's Hugging Face cache, ``_hf``; not cached: BLOCKED with the pre-fetch command), 480 requests
at concurrency 64 (ROCM_TEST_PROFILER_REQUESTS, ROCM_TEST_PROFILER_CONCURRENCY; closed-loop, the CI form of the serving
method) after 64 warm-up requests. Sessions (drivers/vllm_session.py; up to 900 s for every replica to answer /health;
SIGINT then SIGKILL after 120 s): unprofiled replicas; replicas each under its own rocprofv3 --kernel-trace (CSV, one
trace directory per process) on the environment's queue path and, when the environment turns the inline path off
(ROCPROFILER_QUEUE_INTERPOSITION=0), on the inline path too. Every GPU of the test must be idle before each start. The
area's rounds (``_rounds.run_rounds``): at least 3 rounds of one session per mode in a seeded random order per round, up
to 5 while an interval straddles its limit (each session starts its own servers, so server-to-server variation is in the
interval; the warm-up requests of each session are the discarded warm-up); every session of a round sends the same
prompts, other prompts per round. Oracle: no request errors; one trace with kernel records per replica; throughput under
kernel trace within 5% of unprofiled (rate metric: unprofiled / profiled - 1): PASS when the upper end of the paired
interval is within it, FAIL when its lower end is above it, else INCONCLUSIVE; every profiled session's replicas start.
Unprofiled replicas that do not start: INFRA_ERROR. When the environment turns the inline path off, the extra inline run
is reported, not judged. Overall and per-replica p99 latency are reported. Needs vllm and aiohttp and at least 2 GPUs.
"""

from __future__ import annotations

import json
import os

from tests.common.profiler.verdict import INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler import _hf, _rounds as rounds
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    busy_pids,
    drivers,
    field,
    log_first_errors,
    log_tails,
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
    visible_gpus,
)

LIMIT = 5.0


def judge(jobs: list[dict], ev: dict, qi: str = "unset") -> Verdict:
    """jobs: {"mode", "round", "rc" (0 when the replicas started), "line" (the load result), "missing" (replicas
    without kernel records)}."""
    ev = dict(ev)
    fails: list[str] = []
    for j in jobs:
        tag = f"{j['mode']}_{j['round']}"
        if j["rc"] != 0:
            fails.append(f"{tag}_replicas_did_not_start")
            continue
        if field(j["line"], "errors") != "0":
            fails.append(f"{tag}_errors={field(j['line'], 'errors')}")
        if j.get("missing"):
            fails.append(f"{tag}_replicas_without_traces={j['missing']}")
    ok = [j for j in jobs if j["rc"] == 0]
    for j in ok:
        j["rps"] = field(j["line"], "req_per_s")
    comps: dict[str, dict] = {}
    reported: list[str] = []
    for m in sorted({j["mode"] for j in jobs} - {"none"}):
        lim = None if (qi_off(qi) and qi_inline_item(m)) else LIMIT
        c = rounds.evaluate(ok, "none", m, "rps", lim, kind="rate")
        ev[f"{m}_req_per_s"] = c["prof"]
        ev[f"{m}_replica_p99_ms"] = med(field(j["line"], "replica_p99_ms") for j in ok if j["mode"] == m)
        if lim is None:
            ev.update(rounds.evidence(f"{m}_throughput_overhead", c))
            reported.append(
                f"{m}: {c['text']} on the inline path, which this environment turns off "
                f"(ROCPROFILER_QUEUE_INTERPOSITION={qi}); reported, not judged"
            )
        else:
            comps[f"{m}_throughput_overhead"] = c
    ev["none_req_per_s"] = med(j["rps"] for j in ok if j["mode"] == "none")
    ev["none_replica_p99_ms"] = med(field(j["line"], "replica_p99_ms") for j in ok if j["mode"] == "none")
    fails, rep = qi_reported(fails, qi)
    return rounds.conclude([Finding("", "failed", f) for f in fails], comps, evidence_=ev, reported=reported + rep)


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - one session per mode and round, and its checks
    bad = torch_check(ctx, "import vllm, aiohttp", "vllm or aiohttp")
    if bad:
        return bad
    model, rev = _hf.VLLM_REPLICA.resolve()
    gpus = visible_gpus(ctx)[:8]
    n = len(gpus)
    if n < 2:
        return Verdict(UNSUPPORTED, reason=f"needs 2 GPUs, this test has {n}")
    port = int(os.environ.get("ROCM_TEST_PROFILER_VLLM_PORT", "18100"))
    nreq = os.environ.get("ROCM_TEST_PROFILER_REQUESTS", "480")
    conc = os.environ.get("ROCM_TEST_PROFILER_CONCURRENCY", "64")
    qi = qi_env(ctx)
    vllm = os.path.join(os.path.dirname(ctx.torch_python), "vllm")
    if not ctx.sh(f"test -x {vllm}").ok:
        vllm = "vllm"
    load = [ctx.torch_python, drivers(ctx, "vllm_replica_load.py"), model, str(port), str(n)]
    ev: dict = {
        "replicas": n,
        "model": model.replace("/", "_"),
        "requests": nreq,
        "concurrency": conc,
        "queue_interposition_env": qi,
        "queue_path_kernel": qi_label("image", qi),
    }
    paths = {"none": None, **{qi_mode("kernel", q): q for q in qi_paths(qi)}}
    if "kernel_inline" in paths:
        ev["queue_path_kernel_inline"] = "inline"

    def one(mode: str, r: int) -> dict:
        q = paths[mode]
        t = ctx.path(f"t_{mode}_{r}")
        busy = busy_pids(ctx, 60, gpus)
        if busy:
            raise RuntimeError(f"other processes on the GPUs of the test: {busy}")
        servers = []
        for i, g in enumerate(gpus):
            pre = []
            if q is not None:
                pre = [ctx.rocprofv3, "--kernel-trace", "-f", "csv", "-d", f"{t}/r{g}/%pid%", "-o", "run", "--"]
            argv = [
                *pre,
                vllm,
                "serve",
                model,
                "--port",
                str(port + i),
                "--gpu-memory-utilization",
                "0.6",
                "--max-model-len",
                "4096",
                *_hf.serve_args(rev),
            ]
            servers.append(
                {
                    "argv": argv,
                    "env": {**_hf.offline_env(), "ROCR_VISIBLE_DEVICES": g},
                    "unset": list(qi_unset(q or "")),
                    "log": ctx.path(f"{mode}_{r}_server{g}.log"),
                    "port": port + i,
                }
            )
        steps = [
            {"tag": "warmup", "run": [*load, "64", "16"], "timeout": 3600},
            {"tag": "load", "run": [*load, nreq, conc, str(1000 + r)], "timeout": 3600},
        ]
        spec = {"servers": servers, "start_timeout": 900, "steps": steps, "stop_timeout": 120}
        rr = ctx.run(
            [ctx.torch_python, drivers(ctx, "vllm_session.py"), "--spec", json.dumps(spec)],
            cwd=ctx.work,
            timeout=900 + len(steps) * 3600 + 600,
            label=f"{mode}_{r}",
        )
        res = next((json.loads(x) for x in reversed(rr.output.splitlines()) if x.startswith("{")), {})
        if not res.get("started"):
            tails = log_tails(ctx, ctx.path(f"{mode}_{r}_server*.log"))
            first = log_first_errors(ctx, ctx.path(f"{mode}_{r}_server*.log"))
            ctx.log(f"{mode} round {r} server logs:\n{tails}\nfirst error lines:\n{first}")
            ev.setdefault("server_log_first_errors", {})[f"{mode}_{r}"] = first
            if q is None:
                raise RuntimeError(f"{mode} replicas did not start in round {r} (see {mode}_{r}_server*.log)")
            ctx.rm(t)
            return {"mode": mode, "round": r, "rc": 1, "line": ""}
        line = res.get("steps", {}).get("load", {}).get("load", "")
        missing = 0
        if q is not None:
            for g in gpus:
                k = sum(sum(v.values()) for v in records(ctx, "by_pid", f"{t}/r{g}").values())
                missing += int(k <= 0)
        ctx.rm(t)
        ctx.log(f"{mode} round {r}: {line} replicas_without_kernel_records={missing}")
        return {"mode": mode, "round": r, "rc": 0, "line": line, "missing": missing}

    try:
        _, v = rounds.run_rounds(ctx.log, tuple(paths), one, lambda js: judge(js, ev, qi), tag="replicas")
    except RuntimeError as e:
        return Verdict(INFRA_ERROR, reason=str(e), evidence=ev)
    return v

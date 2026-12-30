# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""vLLM serving a 70B FP8 model with tensor parallel 8 on one node (fewer GPUs: the largest fitting power of two), GPU
graphs on (vLLM default), streaming load (the node helper's vllm_stream_load.py; closed-loop, the CI form of the serving
method), one of two load profiles:

  chat  1,024 input and 1,024 output tokens at concurrency 64, 90 s rounds
  long  8K and 32K prompts with chunked prefill, 512 output tokens, concurrency 16, 120 s rounds

Model ROCM_TEST_PROFILER_VLLM_TP_MODEL (default RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8) from the local Hugging Face
cache at its pinned revision, offline only (``_hf``; ROCM_TEST_PROFILER_HF_HUB names the cache; an override takes
ROCM_TEST_PROFILER_VLLM_TP_MODEL_REVISION; not cached: BLOCKED with the pre-fetch command). Server sessions
(drivers/vllm_session.py; offline hub, every GPU of the test), each starting its own server and sending one full
discarded load round first (warm-up): unprofiled; under a rocprofv3 --kernel-trace prefix (CSV, one trace directory per
process) on the environment's queue path and, when the environment turns the inline path off
(ROCPROFILER_QUEUE_INTERPOSITION=0), once more on the inline path; with the engine's torch.profiler configured (stack
recording off) and driven by /start_profile and /stop_profile: a round before the window (profiler loaded, not
collecting), a round inside it, and a round after it. The area's rounds (``_rounds.run_rounds``): at least 3 rounds of
one session per mode in a seeded random order per round, up to 5 while an interval straddles its limit (each session is
its own server process, so server-to-server variation is in the interval). Oracle: no request errors; kernel records
from at least TP worker processes; a torch.profiler trace with GPU kernels from at least TP workers (unreadable trace
files are not judged as empty: INCONCLUSIVE); decode latency (median inter-token latency) under kernel trace within 5%
and before the window within 1% of the unprofiled sessions: PASS when the upper end of the paired interval is within the
limit, FAIL when its lower end is above it, else INCONCLUSIVE. Throughput is reported only (requests of equal length
finish in waves). Inside the window, TTFT, ITL and the stop time are reported. The round after the window is reported,
not judged: vLLM documents its engine profiler as a developer tool for a few requests. On a host that was suspended
since boot, torch.profiler traces without kernels are the known clock-domain defect. Every GPU of the test must be idle
at the start of each session. When the environment turns the inline path off, the extra inline run is reported, not
judged; an unprofiled server not starting is INFRA_ERROR.
"""

from __future__ import annotations

import contextlib
import json
import os

from tests.common.profiler.verdict import BLOCKED, INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler import _hf, _rounds as rounds
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import (
    busy_pids,
    clock_gap_checked,
    drivers,
    du_bytes,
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
    tool_json,
    torch_check,
    tprof_known,
    visible_gpus,
)

KNOWN_KEYS = ("kineto_clock_gap",)
PROFILES = {
    "chat": {"load": ["128", "64", "1024", "1024"], "round_s": "90", "maxlen": "4096", "window_s": "60"},
    "long": {"load": ["32", "16", "8192,32768", "512"], "round_s": "120", "maxlen": "34816", "window_s": "90"},
}
LIMITS = {"kernel": 5.0, "before": 1.0}


def judge(jobs: list[dict], ev: dict, qi: str, tp: int, gap: float) -> Verdict:  # noqa: C901 - one block per check
    """jobs: {"mode" (none, kernel, kernel_inline, tprof), "round", "rc" (0 when the server started), "lines"
    {round tag: load line}, "expect" (the round tags that must have a load line), "step_rc" {round tag: the load
    client's exit status}, "itl" (main round; tprof: before the window), "itl_inside", "itl_after", "kp" (processes
    with kernel records), "tr" (torch_traces), "stop_s"}. Every failed item and every path's latency in one verdict;
    the extra inline run's items are reported, not judged, when the environment turns the inline path off. An expected
    load round without a result line (client crashed or hit its time limit) is a failure of a profiled session and
    INFRA_ERROR in an unprofiled one."""
    ev = dict(ev)
    fails: list[str] = []
    unread: list[str] = []
    for j in jobs:
        tag = f"{j['mode']}_{j['round']}"
        if j["rc"] != 0:
            fails.append(f"{tag}_server_did_not_start")
            continue
        noload = [
            f"{tag}_{t}_no_load_result(rc={(j.get('step_rc') or {}).get(t)})"
            for t in j.get("expect", ())
            if not j["lines"].get(t)
        ]
        if noload and j["mode"] == "none":
            return Verdict(
                INFRA_ERROR, reason="unprofiled session without a load result: " + ", ".join(noload), evidence=ev
            )
        fails += noload
        for t, line in j["lines"].items():
            if field(line, "errors") != "0":
                fails.append(f"{tag}_{t}_errors={field(line, 'errors')}")
        if j["mode"].startswith("kernel") and (j.get("kp") or 0) < tp:
            fails.append(f"{tag}_records_from_{j.get('kp')}_of_{tp}_workers")
        tr = j.get("tr") or {}
        if j["mode"] == "tprof" and not (tr.get("files_with_kernels") or 0) >= tp:
            fk = tr.get("files_with_kernels")
            if (tr.get("unreadable") or 0) > 0:
                unread.append(f"{tag}_torch_traces_with_kernels_{fk}_of_{tp}_with_{tr['unreadable']}_unreadable")
            else:
                fails.append(f"torch_traces_with_kernels_{fk}_of_{tp}_round{j['round']}")
    ok = [j for j in jobs if j["rc"] == 0]
    none = [j for j in ok if j["mode"] == "none"]
    tpr = [j for j in ok if j["mode"] == "tprof"]
    ev.update(
        none_tok_per_s=med(field(j["lines"].get("main"), "out_tok_per_s") for j in none),
        none_ttft_p99_ms=med(field(j["lines"].get("main"), "ttft_p99_ms") for j in none),
        none_itl_p50_ms=med(j.get("itl") for j in none),
        inside_ttft_p99_ms=med(field(j["lines"].get("inside"), "ttft_p99_ms") for j in tpr),
        inside_itl_p50_ms=med(j.get("itl_inside") for j in tpr),
        stop_profile_s=med(j.get("stop_s") for j in tpr),
        torch_trace_bytes=med((j.get("tr") or {}).get("bytes") for j in tpr),
    )
    comps: dict[str, dict] = {}
    reported: list[str] = []
    for m in sorted({j["mode"] for j in ok} - {"none", "tprof"}):
        lim = None if (qi_off(qi) and qi_inline_item(m)) else LIMITS["kernel"]
        c = rounds.evaluate(ok, "none", m, "itl", lim)
        ev[f"{m}_tok_per_s"] = med(field(j["lines"].get("main"), "out_tok_per_s") for j in ok if j["mode"] == m)
        if lim is None:
            ev.update(rounds.evidence(f"{m}_itl_overhead", c))
            reported.append(
                f"{m}: ITL {c['text']} on the inline path, which this environment turns off "
                f"(ROCPROFILER_QUEUE_INTERPOSITION={qi}); reported, not judged"
            )
        else:
            comps[f"{m}_itl_overhead"] = c
    if tpr:
        comps["before_itl_overhead"] = rounds.evaluate(ok, "none", "tprof", "itl", LIMITS["before"])
        for nm in ("inside", "after"):
            c = rounds.evaluate(ok, "none", "tprof", f"itl_{nm}", None)
            ev.update(rounds.evidence(f"{nm}_itl_overhead", c))
            reported.append(
                f"ITL {nm} the engine-profiler window: {c['text']}; reported, not judged (vLLM documents "
                "its engine profiler as a developer tool for a few requests)"
            )
    fails, rep = qi_reported(fails, qi)
    findings = [Finding("", "failed", f, tprof_known(f, gap)) for f in fails]
    return rounds.conclude(findings, comps, evidence_=ev, reported=reported + rep, not_judged=unread)


class SessionInfraError(Exception):
    """The node was not in the state a session needs: GPUs busy before it, or processes left after it."""


def run(ctx: CaseContext) -> Verdict:
    """The case; a busy GPU before a session or a process left after one is INFRA_ERROR (a leftover worker would hold
    the next session's GPUs: OOM or contention judged as overhead)."""
    try:
        return _run(ctx)
    except SessionInfraError as e:
        return Verdict(INFRA_ERROR, reason=str(e))


def _run(ctx: CaseContext) -> Verdict:  # noqa: C901 - one server session per mode and round
    bad = torch_check(ctx, "import vllm, aiohttp", "vllm or aiohttp")
    if bad:
        return bad
    profile = ctx.case.args[0]
    prof = PROFILES[profile]
    busy = busy_pids(ctx, 30)
    if busy:
        return Verdict(INFRA_ERROR, reason=f"other processes on the GPUs of the test: {busy}")
    model, rev = _hf.VLLM_TP.resolve()
    gpus = visible_gpus(ctx)
    hw = ctx.hw()
    m = tool_json(
        ctx,
        "vllm_model.py",
        model,
        "8",
        "0.85",
        str(len(gpus)),
        str(hw.get("mem_gb") or 0),
        os.environ.get("ROCM_TEST_PROFILER_TP", ""),
        os.environ.get("ROCM_TEST_PROFILER_HF_HUB", ""),
        rev,
    )
    if not m.get("cached"):
        return Verdict(BLOCKED, reason=_hf.blocked_reason([(model, rev)]).removeprefix("BLOCKED: "))
    tp = m.get("tp")
    if not tp:
        return Verdict(UNSUPPORTED, reason=f"hardware tier too small: {m.get('info')}")
    qi = qi_env(ctx)
    port = os.environ.get("ROCM_TEST_PROFILER_VLLM_PORT", "18200")
    env = {"HF_HUB_OFFLINE": "1", "TMPDIR": ctx.path("tmp"), **({"HF_HUB_CACHE": m["hub"]} if m.get("hub") else {})}
    ctx.sh(f"mkdir -p {ctx.path('tmp')}")
    vllm = os.path.join(os.path.dirname(ctx.torch_python), "vllm")
    if not ctx.sh(f"test -x {vllm}").ok:
        vllm = "vllm"
    serve = [
        vllm,
        "serve",
        model,
        "--tensor-parallel-size",
        str(tp),
        "--gpu-memory-utilization",
        "0.85",
        "--max-model-len",
        prof["maxlen"],
        "--enable-chunked-prefill",
        *_hf.serve_args(rev),
        "--port",
        port,
    ]
    load = [ctx.torch_python, f"{ctx.node.helper_dir}/vllm_stream_load.py", model, port, *prof["load"]]
    warm = {"tag": "warmup", "run": load, "timeout": 3600}

    def rnd(tag: str, seconds: str | None = None) -> dict:
        return {"tag": tag, "run": [*load, seconds or prof["round_s"]], "timeout": 3600}

    def session(tag: str, prefix: list[str], extra: list[str], steps: list[dict], unset=(), start_s=1800) -> dict:
        spec = {
            "servers": [
                {
                    "argv": [*prefix, *serve, *extra],
                    "env": env,
                    "unset": list(unset),
                    "log": ctx.path(f"{tag}_server.log"),
                    "port": int(port),
                }
            ],
            "start_timeout": start_s,
            "steps": steps,
            "stop_timeout": 300,
        }
        busy = busy_pids(ctx, 60)
        if busy:
            raise SessionInfraError(f"other processes on the GPUs of the test before the {tag} session: {busy}")
        r = ctx.run(
            [ctx.torch_python, drivers(ctx, "vllm_session.py"), "--spec", json.dumps(spec)],
            cwd=ctx.work,
            timeout=start_s + 4 * 3600 + 600,
            env=env,
            unset=unset,
            label=tag,
        )
        res = {"started": False, "steps": {}}
        for line in reversed(r.output.splitlines()):
            if line.startswith("{"):
                with contextlib.suppress(ValueError):
                    res = json.loads(line)
                break
        if res.get("left"):
            raise SessionInfraError(
                f"processes left running after the {tag} session (SIGINT, then SIGKILL): {res['left']}"
            )
        if not res.get("started"):
            tails = log_tails(ctx, ctx.path(f"{tag}_server.log"), 60)
            first = log_first_errors(ctx, ctx.path(f"{tag}_server.log"))
            ctx.log(f"{tag} server log:\n{tails}\nfirst error lines:\n{first}")
            ev.setdefault("server_log_tails", {})[tag] = tails
            ev.setdefault("server_log_first_errors", {})[tag] = first
        return res

    ev: dict = {"profile": profile, "tp": tp, "model": model.split("/")[-1], "queue_interposition_env": qi}
    paths = {"none": None, **{qi_mode("kernel", q): q for q in qi_paths(qi)}, "tprof": None}
    for km, q in paths.items():
        if km.startswith("kernel"):
            ev[f"queue_path_{km}"] = qi_label(q or "image", qi)
    tpd = ctx.path("tp")
    cfg = json.dumps({"profiler": "torch", "torch_profiler_dir": tpd, "torch_profiler_with_stack": False})
    url = f"http://127.0.0.1:{port}"
    gap = float(ctx.facts().get("clock_gap_s") or 0.0)

    def one(mode: str, r: int) -> dict:
        tag = f"{mode}_{r}"
        job: dict = {"mode": mode, "round": r, "rc": 0, "lines": {}}
        if mode == "tprof":
            ctx.rm(tpd)
            ctx.sh(f"mkdir -p {tpd}")
            steps = [
                warm,
                rnd("before"),
                {"tag": "start_profile", "post": f"{url}/start_profile"},
                rnd("inside", prof["window_s"]),
                {"tag": "stop_profile", "post": f"{url}/stop_profile"},
                rnd("after"),
            ]
            res = session(tag, [], ["--profiler-config", cfg], steps)
        elif mode == "none":
            res = session(tag, [], [], [warm, rnd("main")])
        else:
            kt = ctx.path(f"kt_{tag}")
            pre = [ctx.rocprofv3, "--kernel-trace", "-f", "csv", "-d", f"{kt}/%pid%", "-o", "run", "--"]
            res = session(tag, pre, [], [warm, rnd("main")], unset=qi_unset(paths[mode] or ""), start_s=2400)
            if res.get("started"):
                job["kp"] = sum(1 for v in records(ctx, "by_pid", kt).values() if sum(v.values()) > 0)
                job["trace_bytes"] = du_bytes(ctx, kt)
            ctx.rm(kt)
        if not res.get("started"):
            if mode == "none":
                raise SessionInfraError(f"the unprofiled server did not start in round {r} (see {tag}_server.log)")
            job["rc"] = 1
            return job
        job["expect"] = ["before", "inside", "after"] if mode == "tprof" else ["main"]
        for t in ("main", "before", "inside", "after"):
            st = res.get("steps", {}).get(t, {})
            if t in job["expect"]:
                job["step_rc"] = {**job.get("step_rc", {}), t: st.get("rc")}
            line = st.get("load", "")
            if line:
                job["lines"][t] = line
        main = job["lines"].get("before" if mode == "tprof" else "main", "")
        job["itl"] = field(main, "itl_p50_ms")
        job["itl_inside"] = field(job["lines"].get("inside", main), "itl_p50_ms")
        job["itl_after"] = field(job["lines"].get("after", main), "itl_p50_ms")
        if mode == "tprof":
            job["tr"] = records(ctx, "torch_traces", tpd)
            job["stop_s"] = res.get("steps", {}).get("stop_profile", {}).get("seconds")
            ctx.rm(tpd)
        ctx.log(f"{tag}: {job['lines']} kp={job.get('kp')} tr={job.get('tr')}")
        return job

    _, v = rounds.run_rounds(ctx.log, tuple(paths), one, lambda js: judge(js, ev, qi, tp, gap), tag=profile)
    return clock_gap_checked(v, gap)

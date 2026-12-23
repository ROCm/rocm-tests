# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Decode through large GPU graphs: vLLM serving a 70B FP8 model with tensor parallel 8 (or what fits the node).

80 layers, so each decode-step graph has on the order of 1,000 kernel nodes. Batches of 64 and 256 requests that start
together, 128 input tokens, 64 and 192 output tokens. Rounds run against an unprofiled server, then against a server
under a rocprofv3 --kernel-trace prefix (CSV, one directory per process), then against a second unprofiled server (the
spread of the two unprofiled servers is the noise band; their order brackets the profiled one). Each worker's kernels
are counted inside each round's time window (client CLOCK_BOOTTIME stamps, the SDK's clock); the extra kernels of the
192-token round over the 64-token round, divided by the 128 extra decode steps, give the kernels per decode step. The
profiled server runs with the environment's queue path and, when the environment turns the inline path off
(ROCPROFILER_QUEUE_INTERPOSITION=0), once more on the inline path (evidence keys inline_*). Oracle: no request errors;
every profiled server starts; kernel records from at least TP workers; per batch size every worker records the same
kernels per decode step (within 1% of the median worker: tensor-parallel ranks replay the same graphs). Latency is
judged against the per-kernel cost of kernel tracing, not against a fixed percentage: the reference is measured in the
same session on the dispatch path being judged (the area's ``_reference_cost`` graph loop: a captured PyTorch GPU graph
of 64 tiny kernels replayed on one GPU, without a profiler and under the same prefix, its records counted; the cost per
graph kernel node; rocprofiler-sdk publishes no per-dispatch figure), and the inter-token latency increase per decode
step must stay within REF_FACTOR (2) times kernels per step x that per-node cost, after subtracting the unprofiled
servers' spread; over it only inside the spread is INCONCLUSIVE. A reference loop where the profiler adds no measurable
time leaves that path not judged (INCONCLUSIVE). The added time per kernel node against the reference, and the overhead
in percent against the 5% kernel-trace tier, are reported, not judged. A reference run that fails without a profiler is
INFRA_ERROR, under the profiler a failure. Latency is judged on every path that ran, also when another item failed (one
FAIL lists both). When the environment turns the inline path off, the extra inline run is reported, not judged (the
environment chose the queue-replacement path, a documented rocprofiler-sdk setting); without that setting the inline
path is the default and judged. The unprofiled server not starting is INFRA_ERROR; a profiled one not starting is a
failure. A round whose load result lacks what the analysis needs (its time window or inter-token latency, e.g. after
request errors) leaves that part not judged (INCONCLUSIVE with the missing keys, unless something failed: the request
errors are then the failure); a load client is limited to 20 minutes (a longer one counts as a request error). Model
ROCM_TEST_PROFILER_VLLM_MODEL (default RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8 at its pinned revision; an override
takes ROCM_TEST_PROFILER_VLLM_MODEL_REVISION), read offline only from ROCM_TEST_PROFILER_HF_HUB or the default Hugging
Face cache (``_hf``; not cached: BLOCKED with the pre-fetch command); port ROCM_TEST_PROFILER_VLLM_PORT (18300);
ROCM_TEST_PROFILER_VLLM_TP forces the tensor-parallel size.
"""

from __future__ import annotations

import json
import os

from tests.common.profiler.command import join
from tests.common.profiler.verdict import BLOCKED, INCONCLUSIVE, INFRA_ERROR, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler import _hf, _reference_cost as reference_cost
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._torch import torch_preconditions
from tests.e2e.profiler.fidelity._util import DRIVERS, wait_idle

QI = "ROCPROFILER_QUEUE_INTERPOSITION"
LIMIT_PCT = 5.0  # kernel-trace tier: reported, not judged
REF_FACTOR = reference_cost.REF_FACTOR  # "clearly above" the reference per-kernel cost


def qi_off(qi_env: str | None) -> bool:
    return (qi_env or "").lower() in ("0", "false", "off", "no")


def qi_paths(qi_env: str | None) -> list[str]:
    return ["image", "inline"] if qi_off(qi_env) else ["image"]


def inline_reported(items: list[str], qi_env: str | None) -> tuple[list[str], list[str]]:
    """(judged, reported lines): items of the extra inline run ('kernel_inline...') are report-only when the
    environment turns the inline path off."""
    if not qi_off(qi_env):
        return list(items), []
    judged = [x for x in items if not x.startswith("kernel_inline")]
    rep = [
        f"{x}: inline path, which this environment turns off ({QI}={qi_env}, a documented rocprofiler-sdk setting); "
        "reported, not judged"
        for x in items
        if x.startswith("kernel_inline")
    ]
    return judged, rep


def analysis_gaps(res: dict[str, dict], ref_us: dict[str, float]) -> list[str]:
    """Per profiled path, what its analysis could not give (the driver's ``analysis_missing`` keys): the record checks
    without the rounds' time window, and the latency of a batch size whose path has a reference but no values."""
    gaps = []
    for km, r in res.items():
        px = "inline_" if km.endswith("_inline") else ""
        miss = ",".join(r.get(f"{px}analysis_missing") or [])
        if f"{px}workers_with_kernels" not in r:
            gaps.append(f"{km} records not judged (missing {miss or 'analysis result'})")
        if km not in ref_us:
            continue
        for b in (64, 256):
            keys = (f"{px}B{b}_itl_kernel_ms", f"B{b}_itl_none_ms", f"B{b}_spread_pct", f"{px}B{b}_kernels_per_step")
            if any(k not in r for k in keys):
                gaps.append(f"{km} B{b} latency not judged (missing {miss or ','.join(k for k in keys if k not in r)})")
    return gaps


def conclude(
    bad: list[str],
    res: dict[str, dict],
    qi_env: str | None,
    ev: dict,
    ref_us: dict[str, float] | None = None,
    not_judged: list[str] | None = None,
) -> Verdict:
    """Record items and latency on every path that ran, inline items report-only under the environment's setting.
    ref_us: per profiled path, the reference cost per graph kernel node in us (``_reference_cost``, measured in this
    run); not_judged: paths whose reference was not measurable (INCONCLUSIVE when nothing failed)."""
    over, band, tier = judge_itl(res, ref_us or {})
    bad, rep = inline_reported(bad, qi_env)
    over, rep2 = inline_reported(over, qi_env)
    band, rep3 = inline_reported(band, qi_env)
    gaps, rep4 = inline_reported(analysis_gaps(res, ref_us or {}), qi_env)
    not_judged = [*(not_judged or []), *gaps]
    reported = rep + rep2 + rep3 + rep4 + tier
    findings = [Finding("", "graph_decode", b) for b in bad] + [Finding("", "itl_overhead_over_limit", o) for o in over]
    if findings:
        return Verdict.from_findings(findings, evidence=ev, reported=reported)
    if band:
        return Verdict(
            INCONCLUSIVE,
            reason=f"ITL increase over the per-kernel reference only within the unprofiled spread: {','.join(band)}",
            evidence=ev,
            reported=reported,
        )
    if not_judged:
        return Verdict(INCONCLUSIVE, reason="not judged: " + "; ".join(not_judged), evidence=ev, reported=reported)
    return Verdict.from_findings([], evidence=ev, reported=reported)


def errors(rounds: dict, mode: str) -> list[str]:
    bad = []
    for b, n, line in rounds.get(mode, []):
        e = next((x.split("=", 1)[1] for x in (line or "").split() if x.startswith("errors=")), "")
        if e != "0":
            bad.append(f"{mode}_B{b}_N{n}_errors={e or 'no_result'}")
    return bad


def judge_paths(res: dict[str, dict], tp: int) -> list[str]:
    """res: {mode: analysis with its key prefix} -> failures of the record checks."""
    bad = []
    for km, r in res.items():
        px = "inline_" if km.endswith("_inline") else ""
        if f"{px}workers_with_kernels" not in r:
            continue  # no time window: not judged (analysis_gaps)
        w = int(r[f"{px}workers_with_kernels"])
        if w < tp:
            bad.append(f"{km}_records_from_{w}_of_{tp}_workers")
        if float(r.get(f"{px}worst_worker_dev_pct", 100.0)) > 1:
            bad.append(f"{km}_workers_disagree_on_kernels_per_step")
    return bad


def judge_itl(res: dict[str, dict], ref_us: dict[str, float]) -> tuple[list[str], list[str], list[str]]:
    """(clearly over the per-kernel cost, over it only within the unprofiled servers' spread, reported tier lines) per
    profiled path and batch size. Allowed increase per decode step: REF_FACTOR x kernels per step x the path's
    reference per-kernel cost; the noise is the two unprofiled servers' spread."""
    over, band, tier = [], [], []
    for km, r in res.items():
        px = "inline_" if km.endswith("_inline") else ""
        for b in (64, 256):
            keys = (f"{px}B{b}_itl_kernel_ms", f"B{b}_itl_none_ms", f"B{b}_spread_pct", f"{px}B{b}_kernels_per_step")
            if any(k not in r for k in keys) or km not in ref_us:
                continue
            itl_k, itl_n, sp, kps = (float(r[k]) for k in keys)
            excess, noise = itl_k - itl_n, sp / 100 * itl_n
            allowed = REF_FACTOR * kps * max(ref_us[km], 0.0) / 1e3
            o = round(100 * (itl_k / itl_n - 1), 2) if itl_n else 0.0
            if kps > 0 and ref_us[km] > 0:
                per = excess * 1e3 / kps
                tier.append(
                    f"{km}_B{b}: {per:.3f} us added per kernel node, {per / ref_us[km]:.2f}x the graph-replay "
                    f"reference {ref_us[km]} us (reported)"
                )
            if o > LIMIT_PCT:
                tier.append(
                    f"{km}_B{b}: inter-token latency +{o}% over the {LIMIT_PCT:g}% kernel-trace tier (reported)"
                )
            if excess <= allowed:
                continue
            tag = f"{km}_B{b}_itl_+{excess:.2f}ms_allowed_{allowed:.2f}ms_noise_{noise:.2f}ms"
            (over if excess - noise > allowed else band).append(tag)
    return over, band, tier


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - the servers, the reference and the analysis in order
    v = torch_preconditions(ctx)
    if v:
        return v
    py = ctx.torch_python
    if ctx.run([py, "-c", "import vllm, aiohttp"], cwd=ctx.work, timeout=600, no_core=False, label="probe").rc != 0:
        return Verdict(UNSUPPORTED, reason="vllm or aiohttp not importable in the PyTorch environment")
    others, _state = wait_idle(ctx, 30)
    if others:
        return Verdict(INFRA_ERROR, reason=f"other GPU processes running (pids {others})")
    driver = ctx.staged_path(DRIVERS, "vllm_decode_driver.py")
    model, rev = _hf.VLLM_DECODE.resolve()
    revarg = ["--revision", rev] if rev else []
    hub = os.environ.get("ROCM_TEST_PROFILER_HF_HUB", "")
    port = os.environ.get("ROCM_TEST_PROFILER_VLLM_PORT") or "18300"

    def call(args: list[str], timeout: float, label: str) -> dict:
        return ctx.node.call("exec", ["--", py, driver, *args], timeout=timeout, label=label, cwd=ctx.work)[1]

    c = call(["cached", "--model", model, *(["--hub", hub] if hub else []), *revarg], 600, "cached")
    if not c.get("cached"):
        return Verdict(BLOCKED, reason=_hf.blocked_reason([(model, rev)]).removeprefix("BLOCKED: "))
    hubarg = ["--hub", c["hub"]] if c.get("hub") else []
    hw = ctx.hw()
    t = call(
        [
            "pick-tp",
            "--model",
            model,
            "--max",
            "8",
            "--ngpu",
            str(hw.get("gpu_count") or 0),
            "--mem-gb",
            str(hw.get("mem_gb") or 0),
            *hubarg,
            *revarg,
        ],
        600,
        "pick_tp",
    )
    if not t.get("tp"):
        return Verdict(
            UNSUPPORTED,
            reason=f"hardware tier too small ({t.get('why')}) gfx={hw.get('gfx')} "
            f"gpus={hw.get('gpu_count')} mem_gb_per_gpu={hw.get('mem_gb')}",
        )
    tp = int(t["tp"])
    ctx.log(f"tensor parallel {tp} ({t.get('info')})")
    serve = [
        model,
        *_hf.serve_args(rev),
        "--tensor-parallel-size",
        str(tp),
        "--gpu-memory-utilization",
        "0.85",
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "256",
    ]
    qi_env = (ctx.facts().get("profiler_env") or {}).get(QI)
    ev: dict = {"tp": tp, "model": model.rsplit("/", 1)[-1], "queue_interposition_env": qi_env or "unset"}

    def serve_rounds(tag: str, rounds: str, prefix: list[str], wait_s: int) -> dict:
        return call(
            [
                "serve",
                "--tag",
                tag,
                "--port",
                port,
                "--out",
                ctx.work,
                "--model",
                model,
                "--rounds",
                rounds,
                "--prefix",
                json.dumps(prefix),
                "--wait-s",
                str(wait_s),
                *hubarg,
                "--",
                *serve,
            ],
            wait_s + 7200,
            tag,
        )

    base = serve_rounds("none", "none", [], 1800)
    if not base.get("up"):
        return Verdict(INFRA_ERROR, reason="the unprofiled server did not start", evidence=ev)
    rounds = dict(base["rounds"])
    bad = errors(rounds, "none")
    ev["graph_capture_logs"] = base.get("graph_capture_logs")

    def prefix_of(q: str, d: str) -> list[str]:
        env = ["env", "-u", QI] if q == "inline" else []
        return [*env, ctx.rocprofv3, "--kernel-trace", "-f", "csv", "-d", f"{d}/%pid%", "-o", "run", "--"]

    up: list[tuple[str, str]] = []
    for q in qi_paths(qi_env):
        km = "kernel_inline" if q == "inline" else "kernel"
        d = ctx.path(f"kt_{km}")
        r = serve_rounds(km, km, prefix_of(q, d), 2400)
        if not r.get("up"):
            bad.append(f"{km}_server_did_not_start")
            ctx.rm(d)
            continue
        rounds.update(r["rounds"])
        bad += errors(rounds, km)
        up.append((q, km))
    base2 = serve_rounds("none2", "none2", [], 1800)
    if not base2.get("up"):
        return Verdict(INFRA_ERROR, reason="the second unprofiled server did not start", evidence=ev)
    rounds.update(base2["rounds"])
    bad += errors(rounds, "none2")
    gpu0 = {"ROCR_VISIBLE_DEVICES": (ctx.facts().get("rocr_visible_devices") or "0").split(",")[0]}
    ref_us: dict[str, float] = {}
    not_judged: list[str] = []
    for q, km in up:
        ref = reference_cost.measure(
            ctx, lambda out, q=q: prefix_of(q, out), label=f"ref_{km}", python=py, env=gpu0, graph=True
        )
        ev[f"ref_{km}"] = ref.text()
        if ref.graph_us is not None:
            ref_us[km] = float(ref.graph_us)  # the cost per graph kernel node (kernel trace records no API calls)
            ev[f"ref_us_per_graph_node_{km}"] = ref_us[km]
            ev[f"ref_us_per_dispatch_{km}"] = ref.dispatch_us
        elif ref.unmeasurable:
            not_judged.append(f"{km} latency ({ref.problem})")
        elif ref.profiled_failed:
            bad.append(f"{km}_reference_failed: {ref.problem}")
        else:
            return Verdict(INFRA_ERROR, reason=f"the reference loop: {ref.problem}", evidence=ev)
    res: dict[str, dict] = {}
    for q, km in up:
        d = ctx.path(f"kt_{km}")
        rf = ctx.path(f"{km}_rounds.json")
        ctx.sh(f"printf %s {join([json.dumps(rounds)])} > {join([rf])}")
        res[km] = call(
            [
                "analyze",
                "--out",
                ctx.work,
                "--tp",
                str(tp),
                "--mode",
                km,
                "--prefix",
                "inline_" if q == "inline" else "",
                "--rounds-file",
                rf,
            ],
            1800,
            f"analyze_{km}",
        )
        legacy = q == "image" and len(qi_paths(qi_env)) == 2
        ev[f"queue_path_{km}"] = f"legacy({QI}={qi_env})" if legacy else "inline"
        ev.update(res[km])
        ctx.log(f"{km}: {res[km]}")
        ctx.rm(d)
    bad += judge_paths(res, tp)
    return conclude(bad, res, qi_env, ev, ref_us, not_judged)

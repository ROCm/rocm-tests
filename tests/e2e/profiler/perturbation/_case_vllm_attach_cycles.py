# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Attach and detach cycles on a running vLLM server under load (heavy, 2 GPUs or more; root or passwordless sudo).

Model ROCM_TEST_PROFILER_VLLM_ATTACH_MODEL (default Qwen/Qwen2-7B-Instruct at its pinned revision, read offline only
from the node's Hugging Face cache, ``_hf``; ROCM_TEST_PROFILER_HF_HUB names another cache) with tensor parallel 2
(ROCM_TEST_PROFILER_VLLM_TP overrides), streaming load at concurrency 32. An unprofiled server gives the baseline (three
60 s rounds). A second server starts with ROCP_TOOL_ATTACH=1: three 60 s rounds attach-ready but idle;
ROCM_TEST_PROFILER_ATTACH_CYCLES (default 20) captures with rocprofv3 --attach <server pid> (children included)
--attach-duration-msec 30000 --kernel-trace, each under a 30 s load round; then three 60 s rounds after the last detach.
Then rocprof-sys-attach captures 30 s on each GPU process of the server. Oracle: no request errors (on the unprofiled
server: INFRA_ERROR); every rocprofv3 capture exits 0 and has readable kernel records from at least TP worker processes
(exit 0 with no worker records is the known attach-skipped defect; fewer workers, unreadable files or a non-zero exit
are new); every rocprof-sys-attach capture has kernels (exit 0 without kernels, or a plain failure exit, is the known
worker-attach defect; a crash, time limit or unreadable database is new); decode latency (ITL p50) attach-ready-idle and
after the cycles within 1% of the baseline, by the area's interval rule (``_rounds.evaluate``: Student-t interval on the
per-round log ratios, rounds paired by number; the two servers run one after the other, so drift between them is in the
interval only as far as it varies between rounds). The GPU processes that run rocprofiler-register's attach thread,
throughput during captures, capture wall time and memory growth per cycle are reported. ROCP_TOOL_ATTACH=1 puts every
queue of the server on the queue-replacement path from start-up (recorded).
"""

from __future__ import annotations

import os

from tests.common.profiler.command import join
from tests.common.profiler.node_helper.exit_status import TIME_LIMIT_RCS
from tests.common.profiler.node_helper.refusal import crashed
from tests.common.profiler.priv import require_root_or_sudo
from tests.common.profiler.verdict import INFRA_ERROR, Finding, Verdict, missing_tool
from tests.e2e.profiler import _hf, _rounds as rounds
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import checked, drive, gpus, kv, no_result, run_exits, torch_precondition
from tests.e2e.profiler.perturbation._vllm_ctl import vllm_setup

ROUNDS = 3
ITL_LIMIT = rounds.OUTSIDE_LIMIT
ATTACH_KEY = "attach_skipped_in_pytorch_processes"
SYS_KEY = "rocprof_sys_attach_vllm_workers"


def itl_jobs(rounds_: dict) -> list[dict]:
    """``_rounds`` jobs of the ITL p50 rounds: base<i> (mode none), idle<i>, after<i>, paired by round number i."""
    jobs = []
    for mode, pfx in (("none", "base"), ("idle", "idle"), ("after", "after")):
        for i in range(1, ROUNDS + 1):
            r = rounds_.get(f"{pfx}{i}")
            if r is not None:
                jobs.append({"mode": mode, "round": i, "itl": r.get("itl_p50_ms")})
    return jobs


def capture_findings(caps: list[dict], tp: int) -> tuple[list[Finding], list[int]]:
    """rocprofv3 --attach captures: a non-zero exit is judged by the exit-status rule (new); unreadable trace files are
    new; a capture that exits 0 with no worker records is the known attach-skipped defect (its signature); one with
    some but fewer than tp workers is new."""
    f, incomplete = [], []
    for i, c in enumerate(caps, 1):
        where = f"cap{i}"
        ex, _ = run_exits([{"rc": c.get("rc"), "profiled": True, "where": where, "text": c.get("tail", "")}])
        w = int(c.get("workers_with_kernels") or 0)
        if ex:
            f += ex
            incomplete.append(i)
        elif c.get("unreadable"):
            f.append(Finding(where, "attach_trace_unreadable", f"{c['unreadable']} trace files could not be read"))
            incomplete.append(i)
        elif w == 0:
            f.append(
                Finding(where, "attach_capture_recorded_no_worker", "exit 0, no worker kernel records", ATTACH_KEY)
            )
            incomplete.append(i)
        elif w < tp:
            f.append(Finding(where, "attach_capture_missed_workers", f"exit 0, {w} of {tp} workers with records"))
            incomplete.append(i)
    return f, incomplete


def sys_findings(sysk: list[dict]) -> tuple[list[Finding], int]:
    """rocprof-sys-attach captures: the known worker-attach defect only with its signature (exit 0 without kernels, or
    a plain non-zero exit that is neither a crash nor a time limit); crashes, time limits and unreadable databases are
    new. Also the number of captures without kernels."""
    f, empty = [], 0
    for x in sysk:
        where = f"sys_{x.get('pid')}"
        rc = x.get("rc")
        if x.get("unreadable"):
            f.append(Finding(where, "rocprof_sys_output_unreadable", f"{x['unreadable']} databases could not be read"))
            continue
        if rc == 0 and (x.get("kernels") or 0) > 0:
            continue
        empty += 1
        ex, _ = run_exits([{"rc": rc, "profiled": True, "where": where, "text": x.get("tail", "")}])
        plain_failure = rc is not None and not crashed(rc) and rc not in TIME_LIMIT_RCS
        if rc == 0 or (ex and plain_failure and ex[0].check == "run_failed"):
            f.append(Finding(where, "rocprof_sys_attach_failed", f"rc {rc}, {x.get('kernels')} kernels", SYS_KEY))
        else:
            f += ex or [Finding(where, "rocprof_sys_attach_failed", f"rc {rc}, {x.get('kernels')} kernels")]
    return f, empty


def judge(res: dict, tp: int) -> Verdict:
    if res.get("server_failed") == "none":
        return Verdict(INFRA_ERROR, reason="the unprofiled server did not start")
    rd = {k: kv(x) for k, x in (res.get("rounds") or {}).items()}
    ev: dict = {
        "tp": tp,
        "gpu_processes": res.get("gpu_processes"),
        "with_attach_thread": res.get("with_attach_thread"),
        "base_itl_p50_ms": [rd.get(f"base{i}", {}).get("itl_p50_ms") for i in range(1, ROUNDS + 1)],
    }
    if res.get("server_failed") == "ready":
        return Verdict.from_findings(
            [Finding("ready", "attach_ready_server_did_not_start", "see ready_server.log")], evidence=ev
        )
    base_err = [k for k, r in rd.items() if k.startswith("base") and r.get("errors") != "0"]
    if base_err:
        return Verdict(INFRA_ERROR, reason=f"request errors on the unprofiled server ({', '.join(base_err)})")
    bad = [
        Finding(k, "request_errors", f"{r.get('errors')} errors")
        for k, r in rd.items()
        if not k.startswith("base") and r.get("errors") != "0"
    ]
    caps = res.get("caps", [])
    for i, c in enumerate(caps, 1):
        if kv(c.get("load")).get("errors") != "0":
            bad.append(Finding(f"cap{i}", "request_errors", f"{kv(c.get('load')).get('errors')} errors"))
    cf, incomplete = capture_findings(caps, tp)
    bad += cf
    sysk = res.get("sys", [])
    sf, empty = sys_findings(sysk)
    bad += sf
    if not sysk:
        bad.append(Finding("rocprof_sys_attach", "no_capture", "no GPU process of the server to attach to"))
    m0, m1 = res.get("mem0") or 0, res.get("mem1") or 0
    ev.update(
        captures_incomplete=len(incomplete),
        capture_rc=[c.get("rc") for c in caps],
        capture_workers_with_kernels=[c.get("workers_with_kernels") for c in caps],
        capture_wall_s=[c.get("wall_s") for c in caps],
        rocprof_sys_attach=[{k: v for k, v in x.items() if k != "tail"} for x in sysk],
        rocprof_sys_attach_without_kernels=empty,
        rss_growth_mb_per_cycle=round((m1 - m0) / max(1, len(caps)), 1),
    )
    jobs = itl_jobs(rd)
    comps = {
        f"{m}_itl": rounds.evaluate(jobs, "none", m, "itl", ITL_LIMIT, min_rounds=ROUNDS) for m in ("idle", "after")
    }
    return rounds.conclude(bad, comps, evidence_=ev)


def run(ctx: CaseContext) -> Verdict:
    v = torch_precondition(ctx, "import vllm, aiohttp")
    if v:
        return v
    require_root_or_sudo(ctx.facts(), "rocprofv3 --attach and rocprof-sys-attach run as root")
    g = gpus(ctx)
    model, rev = _hf.VLLM_ATTACH.resolve()
    setup = vllm_setup(ctx, model, len(g), mx=2, util=0.8, min_gpus=2, revision=rev)
    if isinstance(setup, Verdict):
        return setup
    if not ctx.sh(f"test -x {join([setup['path_prepend'] + '/rocprof-sys-attach'])}").ok:
        return missing_tool(
            "rocprof-sys-attach", rock=True, detail="not in the profiler install (ROCM_TEST_PROFILER_ROCPROF_SYS_DIR)"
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

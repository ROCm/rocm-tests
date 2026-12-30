# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Training with asynchronous checkpoints, then a forced communication hang with the PyTorch flight recorder on (heavy,
2 to 8 GPUs).

workloads/ckpt_hang.py: ~1.2 B-parameter transformer, DDP on every GPU (up to 8), torch.distributed.checkpoint
async_save every 20 of 60 steps to local disk. Checkpoint phase, one run each: unprofiled; every rank under rocprofv3
--kernel-trace; a torch.profiler window over steps 18-22 (it overlaps the step-20 checkpoint). Hang phase, unprofiled
and under kernel trace: rank 1 stops calling collectives at step 30, the 60 s process-group timeout fires the watchdog,
which dumps the flight recorder. Oracle: the unprofiled checkpoint run exits 0 with finite losses and both saves, and
the unprofiled hang starts on every rank and ends within 10 minutes with a flight-recorder dump (else the case cannot
judge: INFRA_ERROR); the profiled checkpoint runs exit 0 with finite losses (the kernel-trace run with both saves); the
window run writes a trace with GPU kernels per rank (unreadable trace files, or a trace count that did not finish, are
not judged: INCONCLUSIVE); in the profiled hang every rank starts the hang, the job ends within 10 minutes, and both the
flight-recorder dumps (as many as in the unprofiled hang) and a kernel trace per rank are written. The work directory
needs 40 GB free (two checkpoints of model and optimizer state per job; BLOCKED otherwise). Checkpoint step times are
reported against the unprofiled run's. On a host that was suspended since boot, missing torch.profiler kernels are the
known clock-gap defect.
"""

from __future__ import annotations

from tests.common.profiler.verdict import BLOCKED, INCONCLUSIVE, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.perturbation._util import checked, drive, gpus, kv, no_result, run_exits, torch_precondition


def _ck_ok(r: dict) -> bool:
    return kv(r.get("line")).get("finite") == "True" and r.get("saves_on_disk") == 2


def judge(res: dict, n: int, clock_gap_s: float = 0.0) -> Verdict:  # noqa: C901 - the checks in their order
    if "disk_free_gb" in res:
        return Verdict(
            BLOCKED,
            reason=f"{res['disk_free_gb']} GB free in the work directory, the checkpoints need "
            f"{res.get('disk_needed_gb')}",
        )
    c0 = res.get("ck_none") or {}
    _, infra = run_exits([{"rc": c0.get("rc"), "profiled": False, "where": "ck_none", "text": c0.get("tail", "")}])
    if infra:
        return infra
    if not _ck_ok(c0):
        return Verdict(
            INFRA_ERROR,
            reason=f"the unprofiled checkpoint run failed (saves {c0.get('saves_on_disk')}, {c0.get('line')!r})",
        )
    hn, hk = res.get("hang_none") or {}, res.get("hang_kernel") or {}
    if "hang_started" in hn and hn["hang_started"] != n:
        return Verdict(INFRA_ERROR, reason=f"the unprofiled hang started on {hn['hang_started']} of {n} ranks")
    if not (hn.get("wall_s") or 0) < 600:
        return Verdict(INFRA_ERROR, reason=f"the unprofiled hang job did not end within 600 s ({hn.get('wall_s')} s)")
    bad: list[Finding] = []
    for tag in ("ck_kernel", "ck_tprof"):
        r = res.get(tag) or {}
        bad += run_exits([{"rc": r.get("rc"), "profiled": True, "where": tag, "text": r.get("tail", "")}])[0]
    r = res.get("ck_kernel") or {}
    if not _ck_ok(r):
        bad.append(Finding("ck_kernel", "checkpoint_run_failed", f"rc {r.get('rc')}, saves {r.get('saves_on_disk')}"))
    if (res.get("ck_kernel") or {}).get("ranks_with_kernels", 0) < n:
        bad.append(Finding("ck_kernel", "ranks_with_kernels", f"{res['ck_kernel'].get('ranks_with_kernels')} of {n}"))
    t = res.get("ck_tprof") or {}
    if kv(t.get("line")).get("finite") != "True":
        bad.append(Finding("ck_tprof", "checkpoint_run_failed", f"rc {t.get('rc')}"))
    tr = kv(res.get("traces"))
    unread = ""
    if str(res.get("traces") or "").startswith("TRACES_ERROR"):
        unread = f"torch.profiler traces not counted: {res['traces'][13:]}"
    elif int(tr.get("files_with_kernels", 0)) < n:
        if int(tr.get("unreadable", 0)) > 0:
            unread = f"tprof traces with kernels {tr.get('files_with_kernels')} of {n}, {tr['unreadable']} unreadable"
        else:
            known = "kineto_clock_gap" if clock_gap_s > 1.0 else None
            bad.append(
                Finding("ck_tprof", "tprof_traces_with_kernels", f"{tr.get('files_with_kernels')} of {n}", known)
            )
    ev = {
        "world": n,
        "step_ms": kv((res.get("ck_none") or {}).get("line")).get("step_ms_median"),
        "ckpt_step_ms": kv((res.get("ck_none") or {}).get("line")).get("ckpt_step_ms_median"),
        "kernel_ckpt_step_ms": kv((res.get("ck_kernel") or {}).get("line")).get("ckpt_step_ms_median"),
        "tprof_ckpt_step_ms": kv(t.get("line")).get("ckpt_step_ms_median"),
        "tprof_trace_kernels": tr.get("kernels"),
        "hang_none_wall_s": hn.get("wall_s"),
        "hang_none_fr_dumps": hn.get("fr_dumps"),
        "hang_kernel_wall_s": hk.get("wall_s"),
        "hang_kernel_fr_dumps": hk.get("fr_dumps"),
        "hang_kernel_ranks_with_kernels": hk.get("ranks_with_kernels"),
        "hang_started": [hn.get("hang_started"), hk.get("hang_started")],
    }
    if not (hn.get("fr_dumps") or 0) >= 1:
        return Verdict(INFRA_ERROR, reason="the unprofiled hang wrote no flight-recorder dump", evidence=ev)
    if "hang_started" in hk and hk["hang_started"] != n:
        bad.append(Finding("hang_kernel", "hang_not_started_on_every_rank", f"{hk['hang_started']} of {n} ranks"))
    if not (hk.get("wall_s") or 0) < 600:
        bad.append(Finding("hang_kernel", "job_did_not_end_in_600s", f"{hk.get('wall_s')} s"))
    if (hk.get("fr_dumps") or 0) < hn["fr_dumps"]:
        bad.append(
            Finding("hang_kernel", "flight_recorder_dumps", f"{hk.get('fr_dumps')} vs {hn['fr_dumps']} unprofiled")
        )
    if (hk.get("ranks_with_kernels") or 0) < n:
        bad.append(Finding("hang_kernel", "kernel_traces", f"from {hk.get('ranks_with_kernels')} of {n} ranks"))
    if bad:
        return Verdict.from_findings(bad, evidence=ev)
    if unread:
        return Verdict(INCONCLUSIVE, reason=f"not judged: {unread}", evidence=ev)
    return Verdict(PASS, evidence=ev)


def run(ctx: CaseContext) -> Verdict:
    v = torch_precondition(ctx, "import torch.distributed.checkpoint as d; d.async_save")
    if v:
        return v
    g = gpus(ctx)
    n = min(len(g), 8)
    if n < 2:
        return Verdict(UNSUPPORTED, reason=f"needs 2 GPUs (gpus={len(g)})")
    spec = {"python": ctx.torch_python, "workloads": ctx.staged["workloads"], "ranks": n, "free_gb": 40}
    res, tail = drive(ctx, "ckpt_flight_recorder.py", spec, timeout=7200)
    if res is None:
        return no_result("ckpt_flight_recorder.py", tail)
    gap = float(ctx.facts().get("clock_gap_s") or 0.0)
    return checked(judge(res, n, gap), clock_gap_s=gap)

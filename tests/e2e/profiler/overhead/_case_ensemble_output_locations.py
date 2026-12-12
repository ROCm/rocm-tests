# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Ensemble of independent single-GPU jobs, one per GPU (up to 8), each under its own rocprofv3 --kernel-trace with the
default (rocpd) output, writing to local disk, to a memory disk (/dev/shm) and, when ROCM_TEST_PROFILER_SHARED_DIR
names one, to a shared filesystem (drivers/ensemble.py starts the jobs together).

Per location: rocprofv3's own start-up (tool initialization) and teardown (output generation, finalization) times,
the median job wall time against the same jobs unprofiled, and the file-metadata system calls and fsyncs of one job
(``strace -f -c``, when strace is installed). opt_app runs 20,000 kernels per job (2,000 for the strace job).
Oracle: every job's trace has all its kernels and every start-up is 1 s or less; teardown and metadata calls are
reported. A job whose HIP call fails without the profiler is INFRA_ERROR; one that fails only under it is a FAIL.
Needs at least 2 GPUs.
"""

from __future__ import annotations

import os
import re

from tests.common.profiler.verdict import FAIL, INFRA_ERROR, PASS, UNSUPPORTED, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.overhead._util import records, round2, tool_json, visible_gpus

K = 20000
STARTUP_MAX_S = 1.0
TIMER = re.compile(r"simple_timer.*?(tool initialization|output generation|tool finalization).*?::\s+([0-9.]+) sec")


def max_timers(logs: list[str]) -> dict[str, float | None]:
    """Largest rocprofv3 phase time over the jobs' logs."""
    best: dict[str, float | None] = {"tool initialization": None, "output generation": None, "tool finalization": None}
    for text in logs:
        for name, v in TIMER.findall(text):
            best[name] = max(best[name] or 0.0, float(v))
    return best


def strace_counts(text: str) -> tuple[str, str]:
    """(metadata calls total, fsync calls) from an ``strace -c`` table."""
    meta = fs = ""
    for line in text.splitlines():
        cols = line.split()
        if cols and cols[-1] == "total" and len(cols) >= 4:
            meta = cols[3]
        elif cols and cols[-1] == "fsync" and len(cols) >= 4:
            fs = cols[3]
    return meta, fs or "0"


def hipfail(text: str) -> str:
    m = re.search(r"^HIPFAIL.*$", text, re.M)
    return m.group(0).replace(" ", "_") if m else ""


def run(ctx: CaseContext) -> Verdict:  # noqa: C901 - locations, jobs and their checks
    opt = ctx.binaries["opt_app"]
    gpus = visible_gpus(ctx)[:8]
    n = len(gpus)
    if n < 2:
        return Verdict(UNSUPPORTED, reason=f"needs 2 GPUs, this test has {n}")
    glist = ",".join(gpus)

    def ens(tag: str, pre: list[str]) -> tuple[float | None, list[str]]:
        res = tool_json(ctx, "ensemble.py", ctx.path(tag), glist, "1800", "--", *pre, opt, "many", str(K), timeout=2400)
        logs = [ctx.sh(f"cat {ctx.path(tag)}_{g}.log").stdout for g in gpus]
        return res.get("median_s"), logs

    def opt_app_check(tag: str, logs: list[str], args: list[str] | None) -> Verdict | None:
        for g, text in zip(gpus, logs, strict=True):
            h = hipfail(text)
            if not h:
                continue
            if args is None:
                return Verdict(INFRA_ERROR, reason=f"opt_app HIP call failed without the profiler ({tag}_{g}: {h})")
            again = ctx.run(
                [opt, *args], cwd=ctx.work, timeout=600, env={"ROCR_VISIBLE_DEVICES": g}, label=f"{tag}_noprof"
            )
            if again.rc == 0:
                return Verdict(
                    FAIL, findings=[Finding(f"{tag}_{g}", "opt_app_hip_call_fails_only_under_the_profiler", h)]
                )
            return Verdict(INFRA_ERROR, reason=f"opt_app HIP call fails without the profiler too ({tag}_{g}: {h})")
        return None

    base, logs = ens("none", [])
    v = opt_app_check("none", logs, None)
    if v:
        return v
    ev: dict = {"jobs": n, "wall_s_unprofiled": base}
    locs = [("local", ctx.path("out_local")), ("tmpfs", f"/dev/shm/rocm_test_profiler_ens_{os.getpid()}")]
    shared = os.environ.get("ROCM_TEST_PROFILER_SHARED_DIR", "")
    if shared:
        locs.append(("shared", f"{shared}/rocm_test_profiler_ens_{os.getpid()}"))
    bad: list[str] = []
    for tag, root in locs:
        ctx.sh(f"rm -rf {root}; mkdir -p {root}")
        w, logs = ens(tag, [ctx.rocprofv3, "--kernel-trace", "-d", f"{root}/{{job}}", "-o", "run", "--"])
        v = opt_app_check(tag, logs, ["many", str(K)])
        if v:
            ctx.sh(f"rm -rf {root}")
            return v
        t = max_timers(logs)
        incomplete = sum(
            1 for g in gpus if records(ctx, "counts", f"{root}/job{g}").get("rocpd", {}).get("kernel", 0) != K
        )
        st = ctx.path(f"strace_{tag}.txt")
        ctx.sh(f"rm -rf {root}/strace; mkdir -p {root}/strace")
        ctx.run(
            [
                "strace",
                "-f",
                "-c",
                "-o",
                st,
                "-e",
                "trace=%file,fsync,fdatasync,unlink,rename",
                ctx.rocprofv3,
                "--kernel-trace",
                "-d",
                f"{root}/strace",
                "-o",
                "run",
                "--",
                opt,
                "many",
                "2000",
            ],
            cwd=ctx.work,
            timeout=900,
            env={"ROCR_VISIBLE_DEVICES": gpus[0]},
            label=f"strace_{tag}",
        )
        meta, fsyncs = strace_counts(ctx.sh(f"cat {st} 2>/dev/null").stdout)
        init = t["tool initialization"]
        ctx.log(
            f"{tag}: wall_s={w} (unprofiled {base}) max_startup_s={init} max_output_s={t['output generation']} "
            f"max_finalize_s={t['tool finalization']} incomplete_traces={incomplete} metadata_calls={meta} "
            f"fsyncs={fsyncs}"
        )
        ev.update(
            {
                f"{tag}_wall_s": w,
                f"{tag}_wall_added_s": round2((w or 0) - (base or 0)),
                f"{tag}_max_startup_s": init,
                f"{tag}_max_output_s": t["output generation"],
                f"{tag}_metadata_calls": meta,
                f"{tag}_fsyncs": fsyncs,
                f"{tag}_incomplete": incomplete,
            }
        )
        if incomplete:
            bad.append(f"{tag}:incomplete_traces={incomplete}")
        if not (init if init is not None else 99) <= STARTUP_MAX_S:
            bad.append(f"{tag}:startup_{init}s")
        if tag == "local":
            ctx.rm(root)
        else:
            ctx.sh(f"rm -rf {root}")
    if not shared:
        ev["shared"] = "not run (set ROCM_TEST_PROFILER_SHARED_DIR)"
    metrics = {k: float(x) for k, x in ev.items() if isinstance(x, (int, float))}
    return Verdict(
        FAIL if bad else PASS, findings=[Finding("", "failed", b) for b in bad], evidence=ev, metrics=metrics
    )

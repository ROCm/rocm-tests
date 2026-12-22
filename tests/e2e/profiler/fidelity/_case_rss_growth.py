# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Host memory growth with traced calls.

api_overhead_bench launch with 1, 2 and 4 million calls under --hip-runtime-trace; maximum resident set size (wait4, as
/usr/bin/time %M) against calls. Oracle: every run finishes with its result line and exits 0 (a run that printed its
result and then exited non-zero or by a signal, for example while writing the database at exit, is a failure); host
memory grows by at most 1 GB per million calls between the first and the last run (more is a per-call leak). MB per
million calls is reported.

Each run needs about 4.6 GB of disk per million calls (temporary trace plus rocpd database at the end of the run): a
run starts only when the work directory's filesystem has that much for the largest run plus a 20 GB margin, otherwise
the case reports "not run: not enough free disk". A run whose console, temporary trace (``.rocprofv3/`` in the work
directory) and output directory all stop changing for 300 s is killed with its process group (``run_stalled``); each
run also has a hard limit of 300 s plus 60 s per million calls, so the whole case stays far below an hour.

On gfx1151 a stalled run under --hip-runtime-trace is the open launch-loop hang of that GPU (the HIP stream's hardware
queue fills up behind a packet whose header was never published): it is reported as
``hip_runtime_trace_queue_stall``, not judged, and the slope is judged on the runs that completed. Every other stall,
timeout or failed run is a failure.
"""

from __future__ import annotations

from tests.common.profiler.verdict import BLOCKED, INCONCLUSIVE, Finding, Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import DRIVERS, exit_problem, tail

CALLS = (1000000, 2000000, 4000000)
LIMIT_MB_PER_MILLION = 1024
DISK_GB_PER_MILLION = 4.6
DISK_MARGIN_GB = 20.0
STALL_S = 300
STALL_KEY = "hip_runtime_trace_queue_stall"
STALL_GFX = ("gfx1151",)


def need_gb() -> float:
    return round(DISK_GB_PER_MILLION * CALLS[-1] / 1e6 + DISK_MARGIN_GB, 1)


def run_limit_s(n: int) -> int:
    return int(300 + 60 * n / 1e6)


def per_million_mb(kb_lo: int, kb_hi: int, n_lo: int = CALLS[0], n_hi: int = CALLS[-1]) -> int:
    return round((kb_hi - kb_lo) / ((n_hi - n_lo) / 1e6) / 1024)


def outcome(n: int, r: dict, gfx: str) -> tuple[str, object]:
    """One run: ("done", max RSS kB), ("disk", text), ("reported", text) or ("finding", Finding)."""
    where = f"calls_{n}"
    if r.get("not_run") == "disk":
        return "disk", (
            f"{where} not run: not enough free disk: needs {r['need_gb']} GB free in {r['disk_path']} "
            f"({DISK_GB_PER_MILLION} GB per million calls at {CALLS[-1] // 1000000} million plus a "
            f"{DISK_MARGIN_GB:g} GB margin), {r['free_gb']} GB free"
        )
    kb = int(r.get("maxrss_kb") or 0)
    if r.get("killed") == "stall":
        detail = (
            f"no progress for {r.get('idle_s')} s (console, temporary trace and output unchanged; "
            f"{r.get('watched_bytes')} bytes written), process group killed after {r.get('wall_s')} s"
        )
        if gfx in STALL_GFX:
            return "reported", f"{STALL_KEY}: {where} under --hip-runtime-trace on {gfx}: {detail} (not judged)"
        return "finding", Finding(where, "run_stalled", detail)
    if r.get("killed") == "timeout":
        return "finding", Finding(where, "run_timed_out", f"still running after {r.get('wall_s')} s, killed")
    if "ns_per_op=" not in (r.get("output") or "") or not kb:
        return "finding", Finding(where, "run_did_not_finish", f"rc {r.get('rc')}: {tail(r.get('output', ''))}")
    ex = exit_problem(where, r.get("rc"), profiled=True, text=str(r.get("output") or ""))
    if isinstance(ex, Finding):
        return "finding", ex
    return "done", kb


def judge(results: dict[int, dict], gfx: str) -> Verdict:
    """Verdict from each run's driver result (runs not reached are absent)."""
    ev: dict = {}
    bad, reported, done = [], [], []
    disk = ""
    for n in CALLS:
        if n not in results:
            continue
        r = results[n]
        kind, val = outcome(n, r, gfx)
        if kind == "disk":
            disk = str(val)
            ev[f"calls_{n}_not_run"] = "disk"
            continue
        ev[f"calls_{n}_mb"] = int(r.get("maxrss_kb") or 0) // 1024
        if kind == "reported":
            reported.append(str(val))
        elif isinstance(val, Finding):
            bad.append(val)
        elif isinstance(val, int):
            done.append((n, val))
    if disk:
        reported.append(disk)
    if bad:
        return Verdict.from_findings(bad, evidence=ev, reported=reported)
    if len(done) < 2:
        if disk and not any(k.startswith(STALL_KEY) for k in reported):
            return Verdict(BLOCKED, reason=disk, evidence=ev, reported=reported)
        return Verdict(
            INCONCLUSIVE,
            reason=f"host memory slope not judged: {len(done)} of {len(CALLS)} runs completed ({'; '.join(reported)})",
            evidence=ev,
            reported=reported,
        )
    (n_lo, kb_lo), (n_hi, kb_hi) = done[0], done[-1]
    per = per_million_mb(kb_lo, kb_hi, n_lo, n_hi)
    ev.update(mb_per_million_calls=per, slope_calls=f"{n_lo}-{n_hi}")
    metrics = {"rss_growth_mb_per_million_calls": float(per)}
    if per <= LIMIT_MB_PER_MILLION:
        return Verdict.from_findings([], evidence=ev, metrics=metrics, reported=reported)
    return Verdict.from_findings(
        [Finding("", "host_memory_leak", f"{per} MB per million calls")],
        evidence=ev,
        metrics=metrics,
        reported=reported,
    )


def run(ctx: CaseContext) -> Verdict:
    exe = ctx.binaries["api_overhead_bench"]
    driver = ctx.staged_path(DRIVERS, "fidelity_driver.py")
    gfx = str(ctx.hw().get("gfx", ""))
    results: dict[int, dict] = {}
    for n in CALLS:
        d = ctx.path(f"t{n}")
        cmd = [ctx.rocprofv3, "--hip-runtime-trace", "-d", d, "-o", "run", "--", exe, "launch", str(n)]
        limit = run_limit_s(n)
        args = ["maxrss", "--timeout", str(limit), "--log", ctx.path(f"r{n}.log"), "--need-gb", str(need_gb())]
        args += ["--stall", str(STALL_S), "--watch", ctx.path(".rocprofv3"), "--watch", d, "--", *cmd]
        _, r = ctx.node.python_script(driver, args, timeout=limit + 600, label=f"calls_{n}", cwd=ctx.work)
        results[n] = r
        ctx.log(
            f"calls={n} max_rss_mb={int(r.get('maxrss_kb') or 0) // 1024} rc={r.get('rc')} "
            f"killed={r.get('killed')} wall_s={r.get('wall_s')} not_run={r.get('not_run')}"
        )
        ctx.rm(d, ctx.path(".rocprofv3"))
        if r.get("not_run"):
            break
    return judge(results, gfx)

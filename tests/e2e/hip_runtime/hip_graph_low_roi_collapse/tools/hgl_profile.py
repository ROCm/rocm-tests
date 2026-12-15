# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocprofv3 runs and rocpd database queries for the HIP graph collapse drivers."""

from __future__ import annotations

import contextlib
import glob
import os
import shutil
import sqlite3
import statistics

import hgl_core as core

# The hardware allows at most two counters per profiled pass.
MAX_COUNTERS_PER_PASS = 2


def rocprofv3() -> str | None:
    exe = os.path.join(core.rocm_path(), "bin", "rocprofv3")
    return exe if os.access(exe, os.X_OK) else shutil.which("rocprofv3")


def _tables(conn: sqlite3.Connection) -> list:
    return [r[0] for r in conn.execute("select name from sqlite_master where type='table'")]


def _find_table(conn: sqlite3.Connection, fragment: str, exclude: str | None = None) -> str | None:
    """rocpd table names carry a per-session UUID suffix, so they are discovered."""
    for name in _tables(conn):
        if fragment in name and (exclude is None or exclude not in name):
            return name
    return None


def _profile_command(exe: str, argv: list, outdir: str, mode: str, counters: list | None) -> list:
    cmd = [exe]
    if counters:
        # A third counter aborts the profiler with "Request exceeds the capabilities of
        # the hardware to collect", and it core-dumps rather than failing cleanly.
        if len(counters) > MAX_COUNTERS_PER_PASS:
            core.fail(f"at most {MAX_COUNTERS_PER_PASS} hardware counters per pass, got {len(counters)}")
        cmd += ["--pmc", *counters]
    elif mode == "kernel":
        cmd += ["--kernel-trace"]
    else:
        cmd += ["--hip-trace"]
    return [*cmd, "-d", outdir, "-o", "r", "--", *argv]


def profile(
    argv: list,
    min_overlap: int | None,
    mode: str = "kernel",
    counters: list | None = None,
    timeout: int | None = None,
) -> str | None:
    """Run a workload under rocprofv3 and return the path to the rocpd database.

    Returns None when rocprofv3 is unavailable, times out, exits non-zero or writes no
    database. A non-zero exit discards the trace: counting queues or averaging API calls
    from a partial trace would report a confident wrong answer.
    """
    exe = rocprofv3()
    if not exe:
        return None
    outdir = core.scratch("prof-")
    cmd = _profile_command(exe, argv, outdir, mode, counters)
    # rocprofv3 runs the workload as its own child, so the whole group has to go on a
    # timeout, not just rocprofv3. soft: a missing trace is reported by the caller.
    proc = core.run_bounded(cmd, timeout or core.PROFILE_TIMEOUT, soft=True, env=core.child_env(min_overlap))
    if proc is None:
        core.say("note: rocprofv3 timed out")
        return None
    if proc.returncode != 0:
        core.say(f"note: profiled run exited {proc.returncode}; trace discarded")
        return None
    dbs = glob.glob(os.path.join(outdir, "**", "*.db"), recursive=True)
    if not dbs:
        core.say("note: rocprofv3 produced no database")
        return None
    return dbs[0]


def _busy_time(rows: list) -> int:
    """Union of the dispatch intervals: concurrent dispatches on different queues are one busy period."""
    busy = 0
    cur_start, cur_end = rows[0][1], rows[0][2]
    for _, start, end in rows[1:]:
        if start > cur_end:
            busy += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    return busy + cur_end - cur_start


def _queue_gaps(rows: list) -> tuple[int, list]:
    """Number of queues, and the positive gaps between consecutive dispatches on each."""
    per_queue: dict = {}
    for queue, start, end in rows:
        per_queue.setdefault(queue, []).append((start, end))
    gaps = []
    for intervals in per_queue.values():
        intervals.sort()
        for i in range(1, len(intervals)):
            gap = intervals[i][0] - intervals[i - 1][1]
            if gap > 0:
                gaps.append(gap)
    return len(per_queue), gaps


def dispatch_timeline(db_path: str) -> dict | None:
    """Idle time around kernel dispatches, from a kernel trace.

    Used instead of hardware counters, which hang on a graph spread across streams. Idle
    GPU time is barrier cost, so the spread-to-collapsed difference gives the overhead.
    """
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        table = _find_table(conn, "rocpd_kernel_dispatch")
        if not table:
            return None
        rows = conn.execute(f"select queue_id, start, end from {table} order by start").fetchall()
    if not rows:
        return None
    span = max(r[2] for r in rows) - rows[0][1]
    if span <= 0:
        return None
    busy = _busy_time(rows)
    queues, gaps = _queue_gaps(rows)
    # Median, because the sweep builds a new graph between points and those few large
    # gaps are not barrier cost.
    return {
        "dispatches": len(rows),
        "queues": queues,
        "busy_pct": round(100.0 * busy / span, 2),
        "median_gap_us": round(statistics.median(gaps) / 1000.0, 3) if gaps else 0.0,
        "idle_per_dispatch_us": round((span - busy) / len(rows) / 1000.0, 3),
    }


def queue_spread(db_path: str) -> dict | None:
    """Distinct hardware queues the kernel dispatches landed on.

    rocpd_kernel_dispatch.queue_id separates collapsed from multi-stream replay.
    rocpd_graph_launch.queue_id does not: it records the launch stream and reads 0 in
    both modes.
    """
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        table = _find_table(conn, "kernel_dispatch")
        if not table:
            return None
        n, q = conn.execute(f"select count(*), count(distinct queue_id) from {table}").fetchone()
    return {"dispatches": n, "queues": q}


def hip_api_stats(db_path: str, api_name: str) -> dict | None:
    """Call count and mean duration of one HIP API, as seen by rocprofv3.

    HIP API calls are rows in rocpd_region, named through rocpd_string. This is the
    host-side cost of the call itself, not the sustained per-launch cost the in-process
    timer reports.
    """
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        region = _find_table(conn, "rocpd_region")
        strings = _find_table(conn, "rocpd_string")
        if not region or not strings:
            return None
        row = conn.execute(
            f"select count(*), avg(r.end - r.start) / 1000.0 from {region} r "
            f"join {strings} s on r.name_id = s.id where s.string = ?",
            (api_name,),
        ).fetchone()
    if not row or not row[0]:
        return None
    return {"calls": row[0], "avg_us": row[1]}


def counter_totals(db_path: str) -> dict:
    """Sum each hardware counter. Joins pmc_id to rocpd_info_pmc.id."""
    with contextlib.closing(sqlite3.connect(db_path)) as conn:
        events = _find_table(conn, "pmc_event", exclude="info_pmc")
        info = _find_table(conn, "info_pmc")
        if not events or not info:
            return {}
        rows = conn.execute(
            f"select i.name, sum(e.value) from {events} e join {info} i on e.pmc_id = i.id group by i.name"
        ).fetchall()
    return dict(rows)

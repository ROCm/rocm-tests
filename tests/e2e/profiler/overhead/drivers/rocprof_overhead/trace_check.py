# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Validate a profiled run's trace against the measured roctx window.

A profiler that silently drops records shows near-zero overhead, so every
traced run is checked: the ``rpo:measure`` range must be present (when marker
tracing is on) and kernel records must exist inside it.  Kernels-per-iteration
from the trace is compared across modes by the driver.
"""

import csv
from pathlib import Path
import sqlite3
from typing import Any

from rocprof_overhead import MEASURE_RANGE


def find_files(trace_dir: Path) -> dict[str, list[Path]]:
    return {
        "rocpd": sorted(trace_dir.rglob("*.db")),
        "kernel_csv": sorted(trace_dir.rglob("*kernel_trace.csv")),
        "marker_csv": sorted(trace_dir.rglob("*marker_api_trace.csv")),
    }


def _tables(conn: sqlite3.Connection) -> set:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")
    return {r[0] for r in rows}


def _merged_busy_ns(intervals: list[tuple[int, int]]) -> int:
    busy, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        busy += cur_e - cur_s
    return busy


def check_rocpd(db: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"source": str(db)}
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        tables = _tables(conn)
        if "kernels" in tables:
            out["kernels_total"] = conn.execute("SELECT COUNT(*) FROM kernels").fetchone()[0]
        window = None
        if "regions" in tables:
            row = conn.execute(
                "SELECT start, end FROM regions WHERE name = ? ORDER BY start LIMIT 1", (MEASURE_RANGE,)
            ).fetchone()
            if row:
                window = (int(row[0]), int(row[1]))
                out["measure_window_ns"] = list(window)
        out["marker_window_found"] = window is not None
        if window and "kernels" in tables:
            rows = conn.execute("SELECT start, end FROM kernels WHERE start >= ? AND end <= ?", window).fetchall()
            out["kernels_in_window"] = len(rows)
            span = window[1] - window[0]
            if span > 0:
                out["gpu_busy_frac_in_window"] = _merged_busy_ns([(int(s), int(e)) for s, e in rows]) / span
        if "memory_copies" in tables:
            out["memory_copies_total"] = conn.execute("SELECT COUNT(*) FROM memory_copies").fetchone()[0]
    finally:
        conn.close()
    return out


def check_csv(kernel_csvs: list[Path]) -> dict[str, Any]:
    total = 0
    for path in kernel_csvs:
        with open(path, newline="", encoding="utf-8") as fh:
            total += sum(1 for _ in csv.DictReader(fh))
    return {"source": [str(p) for p in kernel_csvs], "kernels_total": total, "marker_window_found": None}


def check(trace_dir: Path) -> dict[str, Any] | None:
    """Result of the workload's trace, or None when there is none; an 'error' key when no file could be read."""
    files = find_files(trace_dir)
    if files["rocpd"]:
        # Helper subprocesses get their own database; keep the workload's.
        results, errors = [], []
        for db in files["rocpd"]:
            try:
                results.append(check_rocpd(db))
            except sqlite3.Error as e:  # not a database, malformed (cut off by a crash)
                errors.append(f"{db.name}: {e}")
        if not results:
            return {"source": [str(p) for p in files["rocpd"]], "error": "; ".join(errors)[:300]}
        return max(results, key=lambda r: (bool(r.get("marker_window_found")), r.get("kernels_total", 0)))
    if files["kernel_csv"]:
        try:
            return check_csv(files["kernel_csv"])
        except (OSError, UnicodeDecodeError, csv.Error) as e:
            return {"source": [str(p) for p in files["kernel_csv"]], "error": f"{e.__class__.__name__}: {e}"[:300]}
    return None

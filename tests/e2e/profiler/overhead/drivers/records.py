#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Read rocprofv3 output on the node for the overhead cases (standard library only); every command prints one JSON line.

records.py counts <dir>
    record counts per output format under <dir> (node helper trace_records): csv / rocpd / json: kernel, copy,
    counter_rows, marker, api, ... and 'unreadable' (files or queries that could not be read, so a cut-off file is not
    mistaken for 0 records)
records.py trace_kernels <dir>
    {"kernels": N}: rocpd kernels rows plus *kernel_trace.csv rows of every process under <dir>
records.py by_pid <dir> [kernel_substring...]
    {pid: {substring: count}} from *kernel_trace.csv under <dir> (one file per process); no substring counts all
records.py rank_kernels <dir>
    {"per_dir": {sub: N}, "unreadable": U}: kernel rows (rocpd and CSV) per immediate subdirectory (rank or process)
records.py rank_records <dir>
    {"per_dir": {sub: {"kernel": N, "api": A}}, "unreadable": U}: kernel and traced API records per subdirectory
records.py rank_window <dir> <t0_ns> <t1_ns>
    {"per_dir": {sub: {"kernel": N, "api": A, "kernel_all": T}}, "unreadable": U}: kernel and traced API records whose
    start lies in [t0, t1] (CLOCK_BOOTTIME, the drivers' timed span ``measure_boot_ns``) per subdirectory, and all
    kernel records
records.py ranks_with_kernels <dir>
    {"ranks": N, "per_pid": {...}}: processes whose kernel_trace.csv has at least one row
records.py durations <dir> <kernel_substring>
    {"n": N, "median_ms": M}: kernels named like the substring in run_kernel_trace.csv (end - start)
records.py counter_rows <dir>
    {"rows": N}: rows of every counter_collection.csv / pmc_perf*.csv (gzip too) under <dir>
records.py torch_traces <dir>
    {"files", "files_with_kernels", "kernels", "bytes", "unreadable"} of torch.profiler JSON traces under <dir>
"""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import statistics
import sys

try:  # imported as a package module, else run as a script (this directory is sys.path[0])
    from . import _node_helper_path
except ImportError:
    import _node_helper_path  # type: ignore[no-redef]
import trace_records

NODE_HELPER = _node_helper_path.HELPER

csv.field_size_limit(1 << 30)


def _rows(path: Path) -> list[dict]:
    return trace_records.csv_rows(path)


def counts(d: str) -> dict:
    """Record counts per output format (node helper trace_records.records)."""
    return trace_records.records(d)


def trace_kernels(d: str) -> dict:
    return {"kernels": trace_records.dir_kernels(d)[0]}


def rank_kernels(d: str) -> dict:
    """{"per_dir": {name: kernels}} for every immediate subdirectory of d (one per rank or process: ``-d d/%rank%`` or
    ``d/%pid%``), rocpd and CSV output both counted; "unreadable": databases that could not be read."""
    return trace_records.rank_kernels(d)


def rank_records(d: str) -> dict:
    """{"per_dir": {name: {"kernel": N, "api": A}}}: kernel and traced API records (HIP, HSA, RCCL) of every immediate
    subdirectory of d, from the first format that has records (rocpd, CSV, JSON); "unreadable": subdirectories whose
    output could not be read."""
    per, bad = {}, 0
    for sub in sorted(p for p in Path(d).glob("*") if p.is_dir()):
        rec = trace_records.records(sub)
        fmt = next((rec[f] for f in ("rocpd", "csv", "json") if rec.get(f) and not rec[f].get("unreadable")), None)
        if fmt is None:
            bad += int(any(rec.get(f, {}).get("unreadable") for f in rec))
            fmt = {}
        per[sub.name] = {"kernel": int(fmt.get("kernel", 0)), "api": int(fmt.get("api", 0))}
    return {"per_dir": per, "unreadable": bad}


ROCPD_WINDOW = (
    ("kernel", "select count(*) from kernels where start >= ? and start <= ?"),
    (
        "api",
        "select count(*) from regions where (category like 'HIP_%' or category like 'HSA_%' or category like "
        "'RCCL_%') and start >= ? and start <= ?",
    ),
    ("kernel_all", "select count(*) from kernels"),
)


def _csv_window(f: Path, t0: int, t1: int) -> tuple[int, int]:
    n = tot = 0
    for r in _rows(f):
        tot += 1
        try:
            if t0 <= int(r.get("Start_Timestamp") or -1) <= t1:
                n += 1
        except ValueError:
            pass
    return n, tot


def window_records(sub: Path, t0: int, t1: int) -> tuple[dict, int]:
    """({kernel, api, kernel_all}, unreadable) of one output directory: records starting inside [t0, t1]."""
    import sqlite3

    c = {"kernel": 0, "api": 0, "kernel_all": 0}
    bad = 0
    for db in sub.rglob("*.db"):
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
            try:
                for key, sql in ROCPD_WINDOW:
                    try:
                        args = () if key == "kernel_all" else (t0, t1)
                        c[key] += con.execute(sql, args).fetchone()[0]
                    except sqlite3.OperationalError as e:
                        if "no such" not in str(e):
                            bad += 1
            finally:
                con.close()
        except sqlite3.Error:
            bad += 1
    for f in sub.rglob("*.csv"):
        try:
            if f.name.endswith("kernel_trace.csv"):
                n, tot = _csv_window(f, t0, t1)
                c["kernel"] += n
                c["kernel_all"] += tot
            elif f.name.endswith(trace_records.CSV_API):
                c["api"] += _csv_window(f, t0, t1)[0]
        except (OSError, csv.Error):
            bad += 1
    return c, bad


def rank_window(d: str, t0: int, t1: int) -> dict:
    per, bad = {}, 0
    for sub in sorted(p for p in Path(d).glob("*") if p.is_dir()):
        per[sub.name], b = window_records(sub, t0, t1)
        bad += b
    return {"per_dir": per, "unreadable": bad}


def by_pid(d: str, kernels: list[str]) -> dict:
    return trace_records.by_pid(d, kernels or [""])


def ranks_with_kernels(d: str) -> dict:
    per = {pid: sum(v.values()) for pid, v in by_pid(d, [""]).items()}
    return {"ranks": sum(1 for v in per.values() if v > 0), "per_pid": per}


def per_dir_kernels(d: str) -> dict:
    res = {}
    for sub in sorted(p for p in Path(d).glob("*") if p.is_dir()):
        f = sub / "run_kernel_trace.csv"
        n = 0
        if f.is_file():
            with open(f, errors="replace") as fh:
                n = max(sum(1 for _ in fh) - 1, 0)
        res[sub.name] = n
    return res


def durations(d: str, name: str) -> dict:
    files = sorted(Path(d).rglob("run_kernel_trace.csv"))
    ms = (
        [
            (int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e6
            for r in _rows(files[0])
            if name in r["Kernel_Name"]
        ]
        if files
        else []
    )
    return {"n": len(ms), "median_ms": statistics.median(ms) if ms else 0}


def counter_rows(d: str) -> dict:
    rows = 0
    for f in Path(d).rglob("*"):
        n = f.name
        if not f.is_file() or not ("counter_collection.csv" in n or ("pmc_perf" in n and ".csv" in n)):
            continue
        opener = gzip.open if n.endswith(".gz") else open
        try:
            with opener(f, "rt", errors="replace") as fh:
                rows += max(sum(1 for _ in fh) - 1, 0)
        except OSError:
            pass
    return {"rows": rows}


def torch_traces(d: str) -> dict:
    """torch.profiler (Kineto) trace files (*.json, *.json.gz): GPU kernel events per file; a file that is not valid
    JSON (truncated or still being written) counts as unreadable, not as an empty trace."""
    files = sorted(f for f in Path(d).rglob("*.json*") if f.is_file() and f.name.endswith((".json", ".json.gz")))
    ks, size = [], 0
    for f in files:
        size += f.stat().st_size
        try:
            with gzip.open(f, "rt") if f.name.endswith(".gz") else open(f) as fh:
                ev = json.load(fh).get("traceEvents", [])
            ks.append(sum(1 for e in ev if e.get("cat") == "kernel"))
        except Exception:  # any unreadable file counts as unreadable
            ks.append(-1)
    return {
        "files": len(files),
        "files_with_kernels": sum(1 for c in ks if c > 0),
        "kernels": sum(c for c in ks if c > 0),
        "bytes": size,
        "unreadable": ks.count(-1),
    }


COMMANDS = {
    "counts": lambda d, rest: counts(d),
    "trace_kernels": lambda d, rest: trace_kernels(d),
    "by_pid": lambda d, rest: by_pid(d, rest),
    "rank_kernels": lambda d, rest: rank_kernels(d),
    "rank_records": lambda d, rest: rank_records(d),
    "rank_window": lambda d, rest: rank_window(d, int(rest[0]), int(rest[1])),
    "ranks_with_kernels": lambda d, rest: ranks_with_kernels(d),
    "per_dir_kernels": lambda d, rest: per_dir_kernels(d),
    "durations": lambda d, rest: durations(d, rest[0]),
    "counter_rows": lambda d, rest: counter_rows(d),
    "torch_traces": lambda d, rest: torch_traces(d),
}


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] not in COMMANDS:
        sys.exit(__doc__)
    res = COMMANDS[argv[1]](argv[2], argv[3:])
    print(json.dumps(res, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

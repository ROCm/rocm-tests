# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Record counts of rocprofv3 output directories (CSV, rocpd, JSON), read on the GPU node.

- ``records(d, formats=FORMATS)``: per output format found under d, the record count per domain: kernel, copy,
  counter_rows, counter_dispatches, pc_sample, marker, api (rocpd and JSON: HIP, HSA and RCCL API calls; CSV: rows of
  the *_api_trace.csv files) and ``unreadable`` (files, or rocpd queries, that could not be read, so 0 records from a
  broken or cut-off file is not mistaken for 0 records written). A missing domain table counts 0.
- ``by_pid(d, kernels, bad=None)``: kernel records per process (kernel_trace.csv, one file per process) and kernel
  substring.
- Readers that return per-file or per-process values (``by_pid``, ``per_dispatch``) take ``bad``: a list that gets the
  path of every file that could not be read (I/O or CSV error, or a header without the expected column), so a caller
  can tell "no records" from "file not read". A rocpd database without any rocpd table (a 0-byte or half-written file)
  counts as unreadable in ``records`` and ``window``.
- ``per_dir_kernels(d)`` / ``rank_kernels(d)``: kernel records per immediate subdirectory (``-d d/%rank%``).
- ``counter_values(d, name, kernel)`` / ``per_dispatch(d, names, kernel)``: counter values of counter_collection.csv.
- ``window(d, t0, t1)``: kernel and API records (rocpd databases under d) that start inside [t0, t1] (the trace's clock,
  CLOCK_BOOTTIME ns), all kernel records, and the most frequent API names inside the window.

Standard library only (staged to the GPU node, Python 3.10 or newer).
"""

from __future__ import annotations

import collections
import contextlib
import csv
import json
from pathlib import Path
import sqlite3

csv.field_size_limit(1 << 30)

FORMATS = ("csv", "rocpd", "json")
CSV_KINDS = (
    ("kernel_trace.csv", "kernel"),
    ("memory_copy_trace.csv", "copy"),
    ("counter_collection.csv", "counter_rows"),
    ("marker_api_trace.csv", "marker"),
)
CSV_API = ("hip_api_trace.csv", "hsa_api_trace.csv", "rccl_api_trace.csv")
ROCPD_QUERIES = (
    ("kernel", ["select count(*) from kernels"]),
    ("copy", ["select count(*) from memory_copies"]),
    ("counter_rows", ["select count(*) from rocpd_pmc_event"]),
    ("pc_sample", ["select count(*) from pc_samples", "select count(*) from rocpd_sample"]),
    ("marker", ["select count(*) from regions where category like 'MARKER%'"]),
    (
        "api",
        [
            "select count(*) from regions where category like 'HIP_%' or category like 'HSA_%' "
            "or category like 'RCCL_%'"
        ],
    ),
)


def csv_rows(path) -> list[dict]:
    with open(path, newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def csv_lines(path) -> int:
    """Data rows of a CSV file (lines minus the header), without parsing it."""
    with open(path, errors="replace") as fh:
        return max(sum(1 for _ in fh) - 1, 0)


def csv_counts(files) -> dict:
    c: collections.Counter = collections.Counter()
    for f in files:
        f = Path(f)
        try:
            rows = csv_rows(f)
        except (OSError, csv.Error):
            c["unreadable"] += 1
            continue
        kind = next((k for suffix, k in CSV_KINDS if f.name.endswith(suffix)), None)
        if kind is None and "pc_sampling" in f.name:
            kind = "pc_sample"
        if kind is None and f.name.endswith(CSV_API):
            kind = "api"
        if kind:
            c[kind] += len(rows)
        if kind == "counter_rows":
            c["counter_dispatches"] += len({r.get("Dispatch_Id") for r in rows})
    return dict(c)


def rocpd_count(db: sqlite3.Connection, sqls) -> tuple[int, int]:
    """(count, unreadable): the first query whose table exists; a missing table or view counts 0."""
    for sql in sqls:
        try:
            return db.execute(sql).fetchone()[0], 0
        except sqlite3.OperationalError as e:
            if "no such" not in str(e):
                return 0, 1
        except sqlite3.Error:
            return 0, 1
    return 0, 0


ROCPD_TABLES = ("kernels", "regions", "rocpd_metadata")


def has_rocpd_schema(db: sqlite3.Connection) -> bool:
    """The database has at least one rocpd table or view (kernels, regions, rocpd_metadata); False when it cannot be
    queried."""
    try:
        q = "select count(*) from sqlite_master where name in ({})".format(",".join("?" * len(ROCPD_TABLES)))
        return bool(db.execute(q, ROCPD_TABLES).fetchone()[0])
    except sqlite3.Error:
        return False


def rocpd_counts(files) -> dict:
    c: collections.Counter = collections.Counter()
    for f in files:
        try:
            db = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
        except sqlite3.Error:
            c["unreadable"] += 1
            continue
        with contextlib.closing(db):
            if not has_rocpd_schema(db):
                c["unreadable"] += 1
                continue
            for key, sqls in ROCPD_QUERIES:
                v, bad = rocpd_count(db, sqls)
                c[key] += v
                c["unreadable"] += bad
    return dict(c)


def json_counts(files) -> dict:
    c: collections.Counter = collections.Counter()
    for f in files:
        try:
            data = json.loads(Path(f).read_text(errors="replace"))
        except (OSError, ValueError):
            c["unreadable"] += 1
            continue
        for tool in data.get("rocprofiler-sdk-tool", []):
            br = tool.get("buffer_records", {})
            cb = tool.get("callback_records", {})
            c["kernel"] += len(br.get("kernel_dispatch", []))
            c["copy"] += len(br.get("memory_copy", []))
            c["pc_sample"] += sum(len(v) for k, v in br.items() if k.startswith("pc_sample"))
            c["marker"] += len(cb.get("marker_api", []))
            c["counter_rows"] += len(cb.get("counter_collection", []))
            c["api"] += sum(len(br.get(k, [])) for k in ("hip_api", "hsa_api", "rccl_api"))
    return dict(c)


def records(d, formats=FORMATS) -> dict:
    """Counts per output format under d (see the module docstring); a format without files is absent."""
    p = Path(d)
    out: dict = {}
    if not p.exists():
        return out
    if "csv" in formats:
        csvs = list(p.rglob("*.csv"))
        if csvs:
            out["csv"] = csv_counts(csvs)
    if "rocpd" in formats:
        dbs = list(p.rglob("*.db"))
        if dbs:
            out["rocpd"] = rocpd_counts(dbs)
    if "json" in formats:
        js = [f for f in p.rglob("*.json") if f.name.endswith("results.json")]
        if js:
            out["json"] = json_counts(js)
    return out


def by_pid(d, kernels, bad: list | None = None) -> dict:
    """{pid: {kernel substring: count}} from kernel_trace.csv files under d (one per process); the pid is the rows'
    Process_Id, else a numeric file-name prefix, else the nearest numeric directory, else the directory name. Files
    that cannot be read, or whose rows have no Kernel_Name column, are appended to *bad*."""
    kernels = list(kernels) or [""]
    res: dict = {}
    for f in Path(d).rglob("*kernel_trace.csv"):
        try:
            rows = csv_rows(f)
        except (OSError, csv.Error):
            if bad is not None:
                bad.append(str(f))
            continue
        if not rows:
            continue
        if "Kernel_Name" not in rows[0]:
            if bad is not None:
                bad.append(str(f))
            continue
        prefix = f.name.split("_")[0]
        num_dirs = [q.name for q in f.parents if q.name.isdigit()]
        pid = rows[0].get("Process_Id") or (prefix if prefix.isdigit() else num_dirs[0] if num_dirs else f.parent.name)
        cnt = res.setdefault(str(pid), {k: 0 for k in kernels})
        for r in rows:
            for k in kernels:
                if k in (r.get("Kernel_Name") or ""):
                    cnt[k] += 1
    return res


def dir_kernels(sub) -> tuple[int, int]:
    """(kernel records, unreadable databases) under one directory, rocpd and CSV output both counted."""
    n, bad = 0, 0
    for db in Path(sub).rglob("*.db"):
        try:
            with contextlib.closing(sqlite3.connect(f"file:{db}?mode=ro", uri=True)) as c:
                n += c.execute("SELECT COUNT(*) FROM kernels").fetchone()[0]
        except sqlite3.Error:
            bad += 1
    for f in Path(sub).rglob("*kernel_trace.csv"):
        n += csv_lines(f)
    return n, bad


def rank_kernels(d) -> dict:
    """{"per_dir": {name: kernels}} for every immediate subdirectory of d (one per rank or process: ``-d d/%rank%`` or
    ``d/%pid%``), rocpd and CSV output both counted; "unreadable": databases that could not be read."""
    per, bad = {}, 0
    for sub in sorted(p for p in Path(d).glob("*") if p.is_dir()):
        per[sub.name], b = dir_kernels(sub)
        bad += b
    return {"per_dir": per, "unreadable": bad}


def counter_values(d, name: str, kernel: str) -> tuple[list[float], int]:
    """(values, unparsable rows or files) of one counter for kernels whose name contains *kernel*."""
    vals, bad = [], 0
    for f in Path(d).rglob("*counter_collection.csv"):
        try:
            rows = csv_rows(f)
        except (OSError, csv.Error):
            bad += 1
            continue
        for r in rows:
            if r.get("Counter_Name") == name and kernel in (r.get("Kernel_Name") or ""):
                try:
                    vals.append(float(r["Counter_Value"]))
                except (TypeError, ValueError, KeyError):
                    bad += 1
    return vals, bad


def per_dispatch(d, names, kernel: str = "", bad: list | None = None) -> dict:
    """{(file, dispatch id): {counter: value}} of the named counters in counter_collection.csv files under d. Files
    that cannot be read, or whose rows lack Counter_Name / Counter_Value, are appended to *bad*."""
    by: dict = collections.defaultdict(dict)
    for f in Path(d).rglob("*counter_collection.csv"):
        try:
            rows = csv_rows(f)
        except (OSError, csv.Error):
            if bad is not None:
                bad.append(str(f))
            continue
        if rows and not {"Counter_Name", "Counter_Value"} <= set(rows[0]):
            if bad is not None:
                bad.append(str(f))
            continue
        for r in rows:
            if kernel in (r.get("Kernel_Name") or "") and r.get("Counter_Name") in names:
                with contextlib.suppress(TypeError, ValueError, KeyError):
                    by[(str(f), r.get("Dispatch_Id"))][r["Counter_Name"]] = float(r["Counter_Value"])
    return dict(by)


API_WHERE = "(category like 'HIP_%' or category like 'HSA_%' or category like 'RCCL_%')"
WINDOW_QUERIES = (
    ("kernel", "select count(*) from kernels where start >= ? and start <= ?", True),
    ("api", f"select count(*) from regions where {API_WHERE} and start >= ? and start <= ?", True),
    ("kernel_all", "select count(*) from kernels", False),
)


def window(d, t0: int, t1: int, top: int = 8) -> dict:
    """{kernel, api, kernel_all, unreadable, top_api: {name: count}}: records of the rocpd databases under d that start
    inside [t0, t1] (kernel_all: every kernel record); a missing table counts 0, a database without any rocpd table
    counts as unreadable."""
    c: collections.Counter = collections.Counter()
    names: collections.Counter = collections.Counter()
    for f in Path(d).rglob("*.db"):
        try:
            db = sqlite3.connect(f"file:{f}?mode=ro", uri=True)
        except sqlite3.Error:
            c["unreadable"] += 1
            continue
        with contextlib.closing(db):
            if not has_rocpd_schema(db):
                c["unreadable"] += 1
                continue
            for key, sql, timed in WINDOW_QUERIES:
                try:
                    c[key] += db.execute(sql, (t0, t1) if timed else ()).fetchone()[0]
                except sqlite3.OperationalError as e:
                    c["unreadable"] += "no such" not in str(e)
                except sqlite3.Error:
                    c["unreadable"] += 1
            try:
                q = f"select name, count(*) from regions where {API_WHERE} and start >= ? and start <= ? group by name"
                names.update(dict(db.execute(q, (t0, t1)).fetchall()))
            except sqlite3.Error:
                pass
    out = {k: int(c.get(k, 0)) for k in ("kernel", "api", "kernel_all", "unreadable")}
    out["top_api"] = dict(names.most_common(top))
    return out

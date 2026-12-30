# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Node-side readers of rocprofv3 output for the fidelity cases (standard library only). Each prints one JSON line.

  fidelity_check.py records <dir> [--kernel-like PATTERN]
      Record counts per output format found under <dir> (node helper trace_records): csv / rocpd / json: kernel, copy,
      counter_rows, counter_dispatches, pc_sample, marker, api (and unreadable files); pftrace: bytes and kernel slices
      (with a Perfetto trace processor); otf2: files.
  fidelity_check.py by_pid <dir> <kernel_substring>...
      {"per_pid": {pid: {kernel_substring: count}}, "unreadable": [files]} from the kernel_trace.csv files under <dir>
      (one per process).
  fidelity_check.py find_key <file.json> <substring>
      {"value": first scalar value whose key contains <substring>, searched recursively, or null}.
  fidelity_check.py pftrace_kernels <file.pftrace or ""> [PATTERN]
      {count, first_ts, last_ts, data_loss} of slices whose name matches PATTERN (SQL LIKE).
  fidelity_check.py trace_processor
      {"path": the Perfetto trace processor or ""}.
  fidelity_check.py first <dir> <suffix>
      {"path": the first file (sorted) under <dir> whose name ends with <suffix>, or ""}.
  fidelity_check.py kfd_regions <dir> <category LIKE pattern>...
      {"dbs": n, "unreadable": u, "<pattern>": count of regions rows per pattern over every .db under <dir>}.
  fidelity_check.py pcs_csv <dir> <num_xcc>
      PC samples of a CSV run: outside recorded dispatches, without an instruction, XCCs seen (with an XCC column).
  fidelity_check.py pcs_json <dir>
      Host-trap PC samples of a JSON run and the XCCs (hw_id.chiplet) seen.
  fidelity_check.py att_summary <dir>
      Thread-trace .att files and decoded per-wave JSON files.
  fidelity_check.py kfd_um <dir>
      KFD page-fault and unmap-from-GPU region records, and records that end before they start (rocpd).
  fidelity_check.py rocshmem <dir>
      {"ranks": [{rank, kernels, rocshmem_records, functions, table}], "unreadable": [files]} from
      <dir>/<rank>/run_results.json.

Every reader that opens record files counts the files it could not read (``unreadable``: a count, or a list of paths),
so a cut-off or corrupt file is never read as "0 records". A reader that crashes prints no JSON line; the controller
then stops the case (it does not read the missing result as an empty one).

The trace processor is ROCM_TEST_PROFILER_TRACE_PROCESSOR, else trace_processor_shell on PATH, else a prebuilt that
Perfetto's trace_processor launcher downloaded (~/.local/share/perfetto/prebuilts).
"""

from __future__ import annotations

import collections
import csv
import glob
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys

try:  # imported as a package module (offline tests), else run as a script (this directory is sys.path[0])
    from . import _node_helper_path
except ImportError:
    import _node_helper_path  # type: ignore[no-redef]
import trace_records

NODE_HELPER = _node_helper_path.HELPER

csv.field_size_limit(1 << 30)
TP_ENV = "ROCM_TEST_PROFILER_TRACE_PROCESSOR"


def _dumps(obj) -> str:
    return json.dumps(obj, separators=(",", ":"))


def _csv_rows(path: Path) -> list[dict]:
    with open(path, newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def trace_processor() -> str | None:
    cand = [os.environ.get(TP_ENV, ""), shutil.which("trace_processor_shell") or ""]
    cand += sorted(glob.glob(os.path.expanduser("~/.local/share/perfetto/prebuilts/trace_processor_shell*")))
    return next((c for c in cand if c and os.access(c, os.X_OK)), None)


def _tp_run(trace: Path, sql: str) -> tuple[list | None, str]:
    """(rows, error): rows None without a trace processor; error '' when it exited 0."""
    tp = trace_processor()
    if not tp:
        return None, "no trace processor"
    q = Path(trace).with_suffix(".fidelity_query.sql")
    q.write_text(sql)
    try:
        r = subprocess.run([tp, "-q", str(q), str(trace)], capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return [], "trace processor timed out (300 s)"
    finally:
        q.unlink(missing_ok=True)
    rows = [x for x in r.stdout.splitlines() if x.strip()]
    err = "" if r.returncode == 0 else f"trace processor rc={r.returncode}: " + " ".join(r.stderr.split())[-160:]
    return (list(csv.reader(rows[1:])) if len(rows) > 1 else []), err


def _tp_query(trace: Path, sql: str) -> list | None:
    """Rows, or None when there is no trace processor or it failed (a failed load must not read as 0 rows)."""
    rows, err = _tp_run(trace, sql)
    return None if err else rows


def pftrace_kernels(trace: str, pattern: str = "%") -> dict:
    """count 0 also when the trace processor cannot read the file (an unreadable trace keeps no kernel); tp_error then
    says why; count None without a trace processor."""
    if not trace or not Path(trace).is_file():
        return {"count": 0, "reason": "no pftrace file"}
    if not re.fullmatch(r"[A-Za-z0-9_%.]+", pattern):
        return {"count": None, "reason": f"pattern {pattern!r} not allowed"}
    p = Path(trace)
    sql = f"select count(*), min(ts), max(ts) from slice where name like '{pattern}';"  # nosec B608 - checked pattern
    rows, err = _tp_run(p, sql)
    if rows is None:
        return {"count": None, "reason": "no trace processor"}
    loss = _tp_query(p, "select name, value from stats where severity = 'data_loss' and value > 0;") or []
    n, t0, t1 = rows[0] if rows else ("0", None, None)
    res = {
        "count": int(n),
        "first_ts": None if t0 in (None, "", "[NULL]") else int(t0),
        "last_ts": None if t1 in (None, "", "[NULL]") else int(t1),
        "data_loss": {k: int(v) for k, v in loss},
    }
    if err:
        res["tp_error"] = err
    return res


def records(d: str, kernel_like: str = "%") -> dict:
    """Counts per format (node helper trace_records.records: csv, rocpd, json; a format's 'unreadable' entry counts
    files or rocpd queries that could not be read, so 0 records from a broken or cut-off file is not mistaken for 0
    records written), plus pftrace kernels (trace processor) and OTF2 files."""
    p = Path(d)
    if not p.exists():
        return {}
    out = trace_records.records(p)
    pf = list(p.rglob("*.pftrace"))
    if pf:
        k = [pftrace_kernels(str(f), kernel_like) for f in pf]
        out["pftrace"] = {
            "bytes": sum(f.stat().st_size for f in pf),
            "kernel": None if any(x["count"] is None for x in k) else sum(x["count"] for x in k),
        }
    otf = [f for f in p.rglob("*") if f.suffix in (".otf2", ".def", ".evt")]
    if otf:
        out["otf2"] = {"files": len(otf)}
    return out


def by_pid(d: str, kernels: list[str]) -> dict:
    bad: list = []
    per = trace_records.by_pid(d, kernels, bad)
    return {"per_pid": per, "unreadable": bad}


def find_key(path: str, sub: str):
    def walk(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if sub in k and not isinstance(v, (dict, list)):
                    return v
                r = walk(v)
                if r is not None:
                    return r
        elif isinstance(o, list):
            for x in o:
                r = walk(x)
                if r is not None:
                    return r
        return None

    return walk(json.loads(Path(path).read_text()))


def first(d: str, suffix: str) -> str:
    p = Path(d)
    if not p.exists():
        return ""
    return next((str(f) for f in sorted(p.rglob("*")) if f.is_file() and f.name.endswith(suffix)), "")


def kfd_regions(d: str, patterns: list[str]) -> dict:
    dbs = sorted(Path(d).rglob("*.db")) if Path(d).exists() else []
    res: dict = {"dbs": len(dbs), "unreadable": 0, **{p: 0 for p in patterns}}
    for f in dbs:
        try:
            with sqlite3.connect(f"file:{f}?mode=ro", uri=True) as c:
                got = [
                    c.execute("select count(*) from regions where category like ?", (p,)).fetchone()[0]
                    for p in patterns
                ]
        except sqlite3.Error as e:
            res["unreadable"] += 1
            res["error"] = str(e)
            continue
        for p, n in zip(patterns, got, strict=True):
            res[p] += n
    return res


def kfd_um(d: str) -> dict:
    """KFD_PAGE_FAULT and KFD_EVENT_UNMAP_FROM_GPU region records and records that end before they start, over every
    rocpd database under <dir>."""
    dbs = sorted(Path(d).rglob("*.db")) if Path(d).exists() else []
    c = {"KFD_PAGE_FAULT": 0, "KFD_EVENT_UNMAP_FROM_GPU": 0}
    bad = unreadable = 0
    sql = 'select category, count(*), sum("end" < start) from regions group by category'
    for f in dbs:
        try:
            with sqlite3.connect(f"file:{f}?mode=ro", uri=True) as db:
                rows = db.execute(sql).fetchall()
        except sqlite3.Error:
            unreadable += 1
            continue
        for cat, n, b in rows:
            if cat in c:
                c[cat] += n
            bad += b or 0
    return {
        "dbs": len(dbs),
        "unreadable": unreadable,
        "faults_rec": c["KFD_PAGE_FAULT"],
        "unmaps_rec": c["KFD_EVENT_UNMAP_FROM_GPU"],
        "bad_time": bad,
    }


def pcs_csv(d: str, nxcc: int) -> dict:
    """PC samples of a CSV run against its kernel trace: samples outside recorded dispatches, samples without a decoded
    instruction, and the XCCs seen when the CSV has a hardware-id column."""
    p = Path(d)
    bad: list[str] = []

    def rows(pattern: str) -> list[dict]:
        out = []
        for f in sorted(p.rglob(pattern)):
            try:
                out += _csv_rows(f)
            except (OSError, csv.Error):
                bad.append(str(f))
        return out

    pcs = rows("*pc_sampling*.csv")
    disp = {r.get("Dispatch_Id") for r in rows("*kernel_trace.csv")}
    if not pcs:
        return {"samples": 0, "unreadable": bad}
    cols = list(pcs[0])
    xc = next((c for c in cols if c.lower() in ("chiplet", "xcc", "xcc_id", "chiplet_id")), None)
    xs = collections.Counter(r[xc] for r in pcs) if xc else {}
    return {
        "samples": len(pcs),
        "outside_dispatches": sum(1 for r in pcs if r.get("Dispatch_Id") not in disp),
        "no_instruction": sum(1 for r in pcs if not (r.get("Instruction") or "").strip()),
        "xcc_column": xc or "none",
        "xccs_seen": len(xs),
        "xccs": nxcc,
        "unreadable": bad,
    }


def pcs_json(d: str) -> dict:
    """Host-trap PC samples of a JSON run and the XCCs (hw_id.chiplet) they came from."""
    f = sorted(Path(d).rglob("*results.json"))
    recs: list = []
    bad: list[str] = []
    if f:
        try:
            tool = json.loads(f[0].read_text(errors="replace"))["rocprofiler-sdk-tool"][0]
            recs = tool["buffer_records"].get("pc_sample_host_trap", [])
            c = collections.Counter(r["record"]["hw_id"]["chiplet"] for r in recs if "hw_id" in r.get("record", {}))
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            bad.append(str(f[0]))
            recs, c = [], collections.Counter()
    else:
        c = collections.Counter()
    return {"json_samples": len(recs), "json_xccs_seen": len(c), "unreadable": bad}


def att_summary(d: str) -> dict:
    """Thread-trace files and decoded per-wave JSON files under <dir>."""
    p = Path(d)
    if not p.exists():
        return {"att_files": 0, "decoded_json": 0}
    return {
        "att_files": sum(1 for _ in p.rglob("*.att")),
        "decoded_json": sum(1 for f in p.rglob("se*_sm*_sl*_wv*.json") if f.is_file()),
    }


def rocshmem(d: str) -> tuple[list[dict], list[str]]:
    """(per rank directory (<dir>/<rank>/run_results.json): kernel records, rocSHMEM API records, distinct rocSHMEM
    functions recorded and the size of the rocSHMEM API table the tool reports; files that could not be read)."""
    out, bad = [], []
    for f in sorted(Path(d).glob("*/run_results.json")):
        try:
            j = json.loads(f.read_text(errors="replace"))["rocprofiler-sdk-tool"][0]
            br = j["buffer_records"]
            ops = {r.get("operation") for r in br.get("rocshmem_api", [])}
            table = next(
                (
                    len(k.get("operations", []))
                    for k in j.get("strings", {}).get("buffer_records", [])
                    if k.get("kind") == "ROCSHMEM_API"
                ),
                0,
            )
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            bad.append(str(f))
            continue
        out.append(
            {
                "rank": f.parent.name,
                "kernels": len(br.get("kernel_dispatch", [])),
                "rocshmem_records": len(br.get("rocshmem_api", [])),
                "functions": len(ops),
                "table": table,
            }
        )
    return out, bad


def main(argv: list[str]) -> int:  # noqa: C901 - one branch per subcommand
    if len(argv) < 2:
        sys.exit(__doc__)
    cmd = argv[1]
    if cmd == "records":
        pat = argv[argv.index("--kernel-like") + 1] if "--kernel-like" in argv else "%"
        print(_dumps(records(argv[2], pat)))
    elif cmd == "by_pid":
        print(_dumps(by_pid(argv[2], argv[3:])))
    elif cmd == "find_key":
        try:
            v = find_key(argv[2], argv[3])
        except (OSError, ValueError):
            v = None
        print(_dumps({"value": v}))
    elif cmd == "trace_processor":
        print(_dumps({"path": trace_processor() or ""}))
    elif cmd == "pftrace_kernels":
        print(_dumps(pftrace_kernels(argv[2], argv[3] if len(argv) > 3 else "%")))
    elif cmd == "first":
        print(_dumps({"path": first(argv[2], argv[3])}))
    elif cmd == "kfd_regions":
        print(_dumps(kfd_regions(argv[2], argv[3:])))
    elif cmd == "pcs_csv":
        print(_dumps(pcs_csv(argv[2], int(argv[3]))))
    elif cmd == "pcs_json":
        print(_dumps(pcs_json(argv[2])))
    elif cmd == "att_summary":
        print(_dumps(att_summary(argv[2])))
    elif cmd == "kfd_um":
        print(_dumps(kfd_um(argv[2])))
    elif cmd == "rocshmem":
        ranks, bad = rocshmem(argv[2])
        print(_dumps({"ranks": ranks, "unreadable": bad}))
    else:
        sys.exit(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

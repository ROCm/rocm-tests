# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Perfetto trace queries for the node-side runner, through Perfetto's ``trace_processor_shell``.

The trace processor is TRACE_PROCESSOR (set by the runner from its spec), else ROCM_TEST_PROFILER_TRACE_PROCESSOR,
else ``trace_processor_shell`` on PATH, else a cached Perfetto prebuilt in the user's home directory.
"""

from __future__ import annotations

import csv
import glob
import os
from pathlib import Path
import shutil
import subprocess

TRACE_PROCESSOR = ""


def trace_processor():
    cand = [TRACE_PROCESSOR, os.environ.get("ROCM_TEST_PROFILER_TRACE_PROCESSOR", "")]
    cand += [shutil.which("trace_processor_shell") or ""]
    cand += sorted(glob.glob(os.path.expanduser("~/.local/share/perfetto/prebuilts/trace_processor_shell*")))
    return next((c for c in cand if c and os.access(c, os.X_OK)), None)


def tp_run(trace, sql):
    """(rows, error): rows None without a trace processor; error '' when it exited 0."""
    tp = trace_processor()
    if not tp:
        return None, "no trace processor"
    q = Path(trace).with_suffix(".query.sql")
    q.write_text(sql)
    try:
        r = subprocess.run([tp, "-q", str(q), str(trace)], capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return [], "trace processor timed out (300 s)"
    finally:
        q.unlink(missing_ok=True)
    rows = [line for line in r.stdout.splitlines() if line.strip()]
    err = "" if r.returncode == 0 else f"trace processor rc={r.returncode}: " + " ".join(r.stderr.split())[-160:]
    return (list(csv.reader(rows[1:])) if len(rows) > 1 else []), err


def tp_query(trace, sql):
    """Rows, or None when there is no trace processor or it failed (a failed load must not read as 0 rows)."""
    rows, err = tp_run(trace, sql)
    return None if err else rows


def pftrace_kernels(trace, pattern="%"):
    """Slices whose name matches *pattern*: count, first and last time stamp, the trace's data-loss statistics. count is
    0 also when the trace processor cannot read the file (an unreadable trace keeps no kernel); tp_error says why."""
    if not trace or not Path(trace).is_file():
        return {"count": 0, "reason": "no pftrace file"}
    q = f"select count(*), min(ts), max(ts) from slice where name like '{pattern}';"  # nosec B608 - runner pattern
    rows, err = tp_run(trace, q)
    if rows is None:
        return {"count": None, "reason": "no trace processor"}
    loss = tp_query(trace, "select name, value from stats where severity = 'data_loss' and value > 0;") or []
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

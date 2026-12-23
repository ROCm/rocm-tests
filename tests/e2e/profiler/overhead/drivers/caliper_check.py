#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Caliper runtime report and rocprofv3 records of one Laghos job; prints one JSON line.

  caliper_check.py <job log> <rocprofv3 trace dir or -> <compare calls: 0|1>

From the log: report (1 when Caliper's runtime-report table is there), per-region calls (max over ranks, summed over
rows of the same region; calls_differ_by_rank names a region whose min and max calls differ), cali_gpu_s (sum of the
"Total GPU time (E)" column), cali_records_r0 (rank 0's "rocprofiler: wrote N activity records", or "none"). From the
trace directory (one rocpd database per rank directory): ranks, ranks_with_kernels, rocprofv3_records_r0 (kernels +
memory copies of rank 0), and with compare calls: regions (Caliper regions except the timestep loop) and
marker_mismatch (ranks and regions whose ROCTx range count differs from Caliper's calls, or "none").
"""

from __future__ import annotations

import glob
import json
import os
import re
import sqlite3
import sys


def report(lines: list[str]) -> tuple[dict, dict[str, int]]:
    out: dict = {}
    hdr = next((i for i, x in enumerate(lines) if x.startswith("Path ") and "time/rank" in x), None)
    out["report"] = int(hdr is not None)
    calls: dict[str, int] = {}
    gpu = 0.0
    if hdr is not None:
        h = lines[hdr]
        s0 = h.find("Min time/rank")

        def col(row: str, label: str) -> str | None:
            e = h.find(label)
            return row[: e + len(label)].split()[-1] if e >= 0 else None

        for row in lines[hdr + 1 :]:
            if not row.strip() or row.startswith("=="):
                break
            name = row[:s0].strip()
            c = col(row, "Calls/rank (max)")
            if c is not None:
                if col(row, "Calls/rank (min)") != c:
                    out["calls_differ_by_rank"] = name.replace(" ", "_")
                calls[name] = calls.get(name, 0) + int(float(c))
            g = col(row, "Total GPU time (E)")
            if g is not None:
                gpu += float(g)
    out["cali_gpu_s"] = f"{gpu:.3f}"
    m = re.search(r"rocprofiler: wrote (\d+) activity records", "\n".join(lines))
    out["cali_records_r0"] = m.group(1) if m else "none"
    return out, calls


def traces(tdir: str, calls: dict[str, int], cmp_calls: bool) -> dict:
    out: dict = {}
    ranks = {}
    for d in sorted(glob.glob(f"{tdir}/*/*.db")):
        db = sqlite3.connect(d)
        k = db.execute("select count(*) from kernels").fetchone()[0]
        c = db.execute("select count(*) from memory_copies").fetchone()[0]
        mk = dict(db.execute("select name, count(*) from regions where category like 'MARKER%' group by name"))
        db.close()
        ranks[os.path.basename(os.path.dirname(d))] = (k, c, mk)
    out["ranks"] = len(ranks)
    out["ranks_with_kernels"] = sum(1 for k, _c, _mk in ranks.values() if k > 0)
    out["rocprofv3_records_r0"] = sum(ranks["0"][:2]) if "0" in ranks else "none"
    if cmp_calls:
        bad = [
            f"r{r}:{n.replace(' ', '_')}:{mk.get(n, 0)}/{v}"
            for r, (_k, _c, mk) in ranks.items()
            for n, v in calls.items()
            if n != "timestep loop" and mk.get(n, 0) != v
        ]
        out["regions"] = len([x for x in calls if x != "timestep loop"])
        out["marker_mismatch"] = ",".join(bad[:4]) or "none"
    return out


def main(argv: list[str]) -> int:
    log, tdir, cmp_calls = argv[1], argv[2], argv[3] == "1"
    with open(log, errors="replace") as f:
        lines = f.read().splitlines()
    out, calls = report(lines)
    if tdir != "-":
        out.update(traces(tdir, calls, cmp_calls))
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

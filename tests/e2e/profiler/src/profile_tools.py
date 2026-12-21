# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Node-side readers of rocprofv3 output for the profiler cases (standard library only).

profile_tools.py counter <dir> <COUNTER> <kernel substring>   JSON summary of one counter's values in the CSV output
profile_tools.py spm_dispatches <dir>                         SPM rows per dispatch and in all from the rocpd database
profile_tools.py tpq <trace_processor> <trace> <sql> [out]     last result line (quotes removed), or the whole CSV
                                                               result into <out>; 'TPQ_FAILED <why>' on a failure
profile_tools.py spm_capable <rocprofv3-avail> <COUNTER>       1 / 0 / unknown: listed by rocprofv3-avail list --spm
profile_tools.py wavefront_counters <rocm> <gfx>               counters of rocprof-compute's Total Wavefronts metric
profile_tools.py topology <gpu index>                         'num_xcc array_count cu_per_simd_array' of that KFD GPU
                                                               (readable GPU nodes only, as ROCr counts them)
profile_tools.py device_mem <gpu index>                       bytes of that GPU's first memory bank (MI300A: at most
                                                               the host's MemTotal)
"""

from __future__ import annotations

import collections
import csv
import glob
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tempfile

csv.field_size_limit(1 << 30)
KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")


def _csv_rows(path):
    with open(path, newline="", errors="replace") as f:
        return list(csv.DictReader(f))


def counter(d, name, kernel):
    """Summary of one counter's values; 'unparsable' counts rows whose value is not a number (or files that could not
    be read)."""
    vals, bad = [], 0
    for f in Path(d).rglob("*counter_collection.csv"):
        try:
            rows = _csv_rows(f)
        except (OSError, csv.Error):
            bad += 1
            continue
        for r in rows:
            if r.get("Counter_Name") == name and kernel in (r.get("Kernel_Name") or ""):
                try:
                    vals.append(float(r["Counter_Value"]))
                except (TypeError, ValueError, KeyError):
                    bad += 1
    if not vals:
        return {"n": 0, "unparsable": bad} if bad else {"n": 0}
    cnt = collections.Counter(vals)
    mode, mode_n = cnt.most_common(1)[0]
    res = {
        "n": len(vals),
        "distinct": len(cnt),
        "mode": mode,
        "mode_n": mode_n,
        "off_mode": len(vals) - mode_n,
        "min": min(vals),
        "max": max(vals),
    }
    if bad:
        res["unparsable"] = bad
    return res


def _count(db, table):
    """Rows of a rocpd view, -1 when it cannot be read."""
    try:
        return int(
            sqlite3.connect(db).execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        )  # nosec B608 - fixed names
    except sqlite3.Error:
        return -1


def spm_dispatches(d):
    """'dispatches=N with_spm=M kernels=K first_launch_only=0|1 spm_rows=R pmc_events=E' from the rocpd views kernels,
    spm_counters and rocpd_pmc_event (R and E: all SPM sample rows, with or without kernel records; -1 unreadable),
    'no_db' without a database."""
    dbs = sorted(glob.glob(f"{d}/**/*results.db", recursive=True))
    if not dbs:
        return "no_db"
    try:
        rows = (
            sqlite3.connect(dbs[0])
            .execute(
                "SELECT k.name, ROW_NUMBER() OVER (PARTITION BY k.name ORDER BY k.dispatch_id), COALESCE(s.n, 0) FROM "
                "kernels k LEFT JOIN (SELECT dispatch_id, COUNT(*) AS n FROM spm_counters GROUP BY dispatch_id) s "
                "ON s.dispatch_id = k.dispatch_id"
            )
            .fetchall()
        )
    except sqlite3.Error as e:
        return f"db_error({type(e).__name__})"
    w = [r for r in rows if r[2]]
    first = int(bool(w) and all(r[1] == 1 for r in w) and len(w) < len(rows))
    return (
        f"dispatches={len(rows)} with_spm={len(w)} kernels={len({r[0] for r in rows})} first_launch_only={first} "
        f"spm_rows={_count(dbs[0], 'spm_counters')} pmc_events={_count(dbs[0], 'rocpd_pmc_event')}"
    )


TPQ_FAILED = "TPQ_FAILED"


def tpq(tp, trace, sql, out=None):
    """trace_processor_shell -q <sql file> <trace>: the last result line without quotes, or the result into out (then
    'written <n> lines'). A failed query (non-zero exit, time-out after 600 s, no result line, the tool cannot run)
    returns 'TPQ_FAILED <why>' (out is then written empty)."""
    with tempfile.NamedTemporaryFile("w", suffix=".sql", delete=False) as q:
        q.write(sql)
    why = ""
    try:
        r = subprocess.run([tp, "-q", q.name, trace], capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        why = "no result within 600 s"
    except OSError as e:
        why = f"{type(e).__name__}: {e}"
    finally:
        Path(q.name).unlink(missing_ok=True)
    if not why and r.returncode != 0:
        tail = (r.stderr.strip().splitlines() or [""])[-1][:120]
        why = f"exit {r.returncode}: {tail}"
    lines = [] if why else [x for x in r.stdout.splitlines() if x.strip()]
    if not why and not lines:
        why = "no result line"
    if out:
        Path(out).write_text("" if why else r.stdout)
        return f"{TPQ_FAILED} {why}" if why else f"written {len(lines)} lines"
    return f"{TPQ_FAILED} {why}" if why else lines[-1].replace('"', "")


def spm_capable(avail, counter_name):
    """1 when rocprofv3-avail list --spm lists the counter for the first GPU shown, 0 when not, unknown when the list
    could not be read (rocprofv3 drops a requested --spm counter without SPM support)."""
    try:
        r = subprocess.run([avail, "list", "--spm"], capture_output=True, text=True, timeout=120)
        text = r.stdout
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    g = n = 0
    found = False
    for line in text.splitlines():
        if re.match(r"^GPU[ \t]*:", line):
            g += 1
        elif g == 1 and line.split() and ":" not in line:
            n += 1
            found = found or counter_name in line.split()
    return ("1" if found else "0") if n else "unknown"


def wavefront_counters(rocm, gfx):
    """Counters in the avg expression of rocprof-compute's 'Total Wavefronts' metric for this GPU (its analysis config
    <gfx>/0700_wavefront.yaml), '' without that config."""
    cfgs = sorted(
        glob.glob(f"{rocm}/libexec/rocprofiler-compute/rocprof_compute_soc/analysis_configs/{gfx}/0700_wavefront.yaml")
    )
    if not cfgs:
        return ""
    found = False
    for line in Path(cfgs[0]).read_text(errors="replace").splitlines():
        if "Total Wavefronts:" in line:
            found = True
            continue
        if found and "avg:" in line:
            names = set(re.findall(r"\b[A-Z][A-Z0-9_]+\b", line)) - {"AVG", "MIN", "MAX", "SUM"}
            return " ".join(sorted(names))
    return ""


def gpu_nodes():
    """(node directory, properties) of the KFD GPU nodes this process can read, in node order: the numbering
    ROCR_VISIBLE_DEVICES uses. A GPU outside the container's device cgroup reads as EPERM and ROCr skips it, so it is
    skipped here too."""
    out = []
    if not KFD_NODES.is_dir():
        return out
    for n in sorted((p for p in KFD_NODES.iterdir() if p.name.isdigit()), key=lambda p: int(p.name)):
        try:
            props = dict(x.split(None, 1) for x in (n / "properties").read_text().splitlines() if " " in x)
        except OSError:
            continue
        if int(props.get("simd_count", "0")) > 0:
            out.append((n, props))
    return out


def topology(idx):
    """num_xcc, array_count (shader engines) and cu_per_simd_array (CU slots per SE) of GPU idx (readable KFD GPU
    nodes in node order)."""
    nodes = gpu_nodes()
    if int(idx) >= len(nodes):
        return ""
    props = nodes[int(idx)][1]
    return (
        f"{props.get('num_xcc', '1').strip()} {props.get('array_count', '').strip()} "
        f"{props.get('cu_per_simd_array', '').strip()}"
    )


def device_mem(idx):
    mem = 0
    nodes = gpu_nodes()
    if int(idx) < len(nodes):
        try:
            bank = (nodes[int(idx)][0] / "mem_banks" / "0" / "properties").read_text()
            mem = int(re.search(r"^size_in_bytes (\d+)", bank, re.M).group(1))
        except (OSError, AttributeError):
            mem = 0
    try:
        info = subprocess.run(["rocminfo"], capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError):
        info = ""
    if re.search(r"Marketing Name:.*MI300A", info):
        m = re.search(r"^MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text(), re.M)
        host = int(m.group(1)) * 1024 if m else 0
        mem = mem if 0 < mem < host else host
    return mem


def main(a):
    if a[0] == "counter":
        print(json.dumps(counter(a[1], a[2], a[3])))
    elif a[0] == "spm_dispatches":
        print(spm_dispatches(a[1]))
    elif a[0] == "tpq":
        print(tpq(a[1], a[2], a[3], a[4] if len(a) > 4 else None))
    elif a[0] == "spm_capable":
        print(spm_capable(a[1], a[2]))
    elif a[0] == "device_mem":
        print(device_mem(a[1]))
    elif a[0] == "topology":
        print(topology(a[1]))
    elif a[0] == "wavefront_counters":
        print(wavefront_counters(a[1], a[2]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Wrappers and output parsers for the hipFile CLI tools (ais-check, ais-stats)."""

import os
import re
import subprocess
import time

from . import hip

AIS_CHECK = os.path.join(hip.ROCM_PATH, "bin", "ais-check")
AIS_STATS = os.path.join(hip.ROCM_PATH, "bin", "ais-stats")
COMPONENTS = ("Kernel P2PDMA support", "HIP runtime", "amdgpu", "hipFile-capable volume")


def _tri(cell):
    return {"yes": True, "no": False, "True": True, "False": False}.get(cell.strip())


def parse_ais_check(text):  # noqa: C901
    """Parse ais-check output into {components, volumes, hip_libraries, warnings, uname}."""
    out = {"components": {}, "volumes": [], "hip_libraries": {}, "warnings": [], "uname": None}
    lines = text.splitlines()
    section, header = None, None
    for raw in lines:
        line = raw.rstrip("\n")
        s = line.strip()
        if s.startswith("Linux "):
            out["uname"] = s
            continue
        if s.startswith("WARNING"):
            out["warnings"].append(s)
            continue
        if s.startswith("Found these HIP libraries"):
            section = "libs"
            continue
        if s.startswith("Mounted volumes"):
            section = "vols"
            continue
        if s.startswith("AIS support in"):
            section = "comp"
            continue
        if not s:
            if section == "vols" and header:
                section = None
            continue
        if section == "libs":
            m = re.match(r"(\S+) \(AIS (supported|NOT supported)\)", s)
            if m:
                out["hip_libraries"][m.group(1)] = m.group(2) == "supported"
        elif section == "vols":
            if s.startswith("MOUNTPOINT"):
                cols = ["MOUNTPOINT", "FSTYPE", "DEVICE", "BACKING", "O_DIRECT", "HIPFILE"]
                header = [(c, line.index(c)) for c in cols]
                continue
            if header is None or s.startswith("No block-backed"):
                continue
            row = {}
            for i, (name, start) in enumerate(header):
                end = header[i + 1][1] if i + 1 < len(header) else None
                row[name.lower()] = line[start:end].strip()
            row["odirect_bool"] = _tri(row["o_direct"])
            row["hipfile_bool"] = _tri(row["hipfile"])
            out["volumes"].append(row)
        elif section == "comp":
            m = re.match(r"(.+?)\s*:\s*(True|False|None)$", s)
            if m:
                out["components"][m.group(1).strip()] = {
                    "True": True,
                    "False": False,
                    "None": None,
                }[m.group(2)]
    return out


def ais_check(args=("-v",), as_root=True, env=None, timeout=120):
    """Run ais-check; returns dict(rc, stdout, stderr, parsed)."""
    cmd = [AIS_CHECK, *args]
    if as_root and os.geteuid() != 0:
        cmd = ["sudo", "-n"] + (["env"] + [f"{k}={v}" for k, v in (env or {}).items()]) + cmd
    run_env = dict(os.environ)
    run_env.update(env or {})
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=run_env)
    parsed = parse_ais_check(out.stdout + "\n" + out.stderr)
    return {
        "rc": out.returncode,
        "stdout": out.stdout,
        "stderr": out.stderr,
        "parsed": parsed,
        "cmd": cmd,
    }


def volume_for(parsed, path):
    """The ais-check volume row whose mountpoint contains ``path`` (longest match)."""
    real = os.path.realpath(path)
    best = None
    for v in parsed["volumes"]:
        mp = v["mountpoint"]
        inside = real == mp or real.startswith(mp.rstrip("/") + "/")
        if inside and (best is None or len(mp) > len(best["mountpoint"])):
            best = v
    return best


_KV = re.compile(r"^(?P<key>[A-Za-z][^:]*?):\s*(?P<val>-?[0-9]+(?:\.[0-9]+)?(?:e[-+]?\d+)?)$")
_HIST_ROW = re.compile(r"^(\d+-(?:\d+|\.\.\.))\s+(.*)$")
HIST_COLUMNS = ["fastpath_read", "fastpath_write", "fallback_read", "fallback_write"]


def _num(v):
    return float(v) if any(c in v for c in ".e") else int(v)


def parse_ais_stats(text):
    """Parse an ais-stats report.

    Returns {"global": {key: value}, "gpus": [{"index", "tables", <key: value>}], "raw"}.
    Histogram tables are {table title: {"<lo>-<hi>" KiB bucket: [4 column values]}} with
    columns in HIST_COLUMNS order.
    """
    res = {"global": {}, "gpus": [], "raw": text}
    cur, table = res["global"], None
    for line in text.splitlines():
        s = line.strip()
        m = re.match(r"^GPU (\d+):$", s)
        if m:
            cur, table = {"index": int(m.group(1)), "tables": {}}, None
            res["gpus"].append(cur)
            continue
        if s.endswith("Histogram") and "tables" in cur:
            table = s
            cur["tables"][table] = {}
            continue
        if s.startswith("IO Size (KiB)"):
            continue
        m = _HIST_ROW.match(s)
        if table and m:
            cur["tables"][table][m.group(1)] = [_num(x) for x in m.group(2).split()]
            continue
        m = _KV.match(s)
        if m:
            table = None
            cur[m.group("key").strip()] = _num(m.group("val"))
    for g in res["gpus"]:
        hist = g["tables"].get("IO Size Histogram", {})
        g["bytes"] = {c: sum(row[i] for row in hist.values() if len(row) > i) for i, c in enumerate(HIST_COLUMNS)}
    return res


def totals(parsed):
    """{fastpath,fallback}_{read,write}_bytes from the report's global section."""
    out = {}
    for k, v in parsed["global"].items():
        m = re.match(r"Total (Fastpath|Fallback) (Read|Write) Size \(B\)", k)
        if m:
            out[f"{m.group(1).lower()}_{m.group(2).lower()}_bytes"] = v
    return out


def ais_stats_attach(pid, immediate=True, timeout=60):
    cmd = [AIS_STATS, "-p", str(pid)] + (["-i"] if immediate else [])
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return {"rc": out.returncode, "stdout": out.stdout, "stderr": out.stderr, "cmd": cmd}


def ais_stats_launch(app_cmd, env=None, timeout=600):
    """`ais-stats APP ARGS...` (launch mode); returns rc/stdout/stderr."""
    cmd = [AIS_STATS, *app_cmd]
    run_env = dict(os.environ)
    run_env.update(env or {})
    t0 = time.perf_counter()
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=run_env)
    return {
        "rc": out.returncode,
        "stdout": out.stdout,
        "stderr": out.stderr,
        "cmd": cmd,
        "wall_s": time.perf_counter() - t0,
    }

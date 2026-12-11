# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocprofv3 feature configurations on feat_app, one run each: exit code, wall time, output files and record counts.

  feat_matrix.py --rocprofv3 R --app FEAT_APP --out DIR --gpus G --hw-profile JSON [config ...]

G is the ROCR_VISIBLE_DEVICES value of every run (its first index chooses the GPU whose XCC and shader-engine layout the
thread-trace configurations use); JSON is the hardware profile of that GPU (pcs_methods, spm, att, xnack, se_count). A
configuration that needs a feature the GPU lacks prints "feat <name> skipped=unsupported(<feature>)". Every other one
prints one line:
  feat <name> rc=<rc> wall_s=<s> files[<file>:<rows or KB> ...] kernels[<k_*>=<n> ...] errors=<n> done=<True|False>
Thread-trace configurations force k_scratch onto CU 0 of SE 0 of every XCC (HSA_CU_MASK) and trace those SEs.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import time

csv.field_size_limit(1 << 30)
PCS = ["--pc-sampling-beta-enabled", "--pc-sampling-unit", "time", "--pc-sampling-method", "host_trap"]
SPM_OK = [
    "--spm-beta-enabled",
    "--spm",
    "SQ_WAVES",
    "--spm-sample-interval",
    "8192",
    "--spm-sample-interval-unit",
    "sclk_cycles",
]
KFD_TOPOLOGY = Path("/sys/class/kfd/kfd/topology/nodes")


def _props(n: Path) -> dict:
    out = {}
    try:
        for line in (n / "properties").read_text().splitlines():
            f = line.split()
            if len(f) == 2 and f[1].lstrip("-").isdigit():
                out[f[0]] = int(f[1])
    except OSError:
        pass
    return out


def layout(gpus: str) -> tuple[int, int]:
    """(XCCs, SEs per XCC) of the GPU whose ROCr index is the whole of `gpus` (1 and 4 when it names several)."""
    nodes = sorted((p for p in KFD_TOPOLOGY.glob("*") if p.name.isdigit()), key=lambda p: int(p.name))
    i = 0
    for n in nodes:
        p = _props(n)
        if p.get("simd_count", 0) <= 0:
            continue
        if str(i) == gpus:
            nx = max(1, p.get("num_xcc", 1))
            return nx, max(1, p.get("array_count", 4) // nx)
        i += 1
    return 1, 4


def configs(gpus: str) -> dict[str, tuple[list[str], dict]]:
    nx, spx = layout(gpus)
    sem = 0
    for x in range(nx):
        sem |= 1 << (x * spx)
    att = ["--att", "--att-target-cu", "0", "--att-shader-engine-mask", f"0x{sem:x}"]
    att_env = {"HSA_CU_MASK": f"0:0-{nx - 1}"}
    return {
        "kt": (["--kernel-trace"], {}),
        "hip": (["--hip-trace"], {}),
        "hip_runtime": (["--hip-runtime-trace"], {}),
        "hsa": (["--hsa-trace"], {}),
        "marker": (["--marker-trace"], {}),
        "copy": (["--memory-copy-trace"], {}),
        "alloc": (["--memory-allocation-trace"], {}),
        "scratch": (["--kernel-trace", "--scratch-memory-trace"], {}),
        "graph": (["--kernel-trace", "--hip-graph-trace"], {}),
        "event": (["--kernel-trace", "--hip-event-trace"], {}),
        "kfd": (["--kfd-trace"], {}),
        "runtime": (["--runtime-trace"], {}),
        "sys": (["--sys-trace"], {}),
        "pmc": (["--pmc", "SQ_WAVES", "GRBM_COUNT"], {}),
        "pcs_1ms": ([*PCS, "--pc-sampling-interval", "1000"], {}),
        "att": ([*att, "--kernel-include-regex", "k_scratch"], att_env),
        "spm_ok": (SPM_OK, {}),
        "c_pmc_kt": (["--pmc", "SQ_WAVES", "--kernel-trace", "--memory-copy-trace"], {}),
        "c_pcs_kt": ([*PCS, "--pc-sampling-interval", "1000", "--kernel-trace", "--memory-copy-trace"], {}),
    }


def unsupported(opts: list[str], env: dict, hw: dict) -> str:
    """The first feature the options (and environment) need that the GPU lacks, or ''."""
    o = f" {' '.join(opts)} "
    pcs = set(hw.get("pcs_methods") or [])
    if " --pc-sampling-beta-enabled " in o:
        m = "stochastic" if "--pc-sampling-method stochastic" in o else "host_trap"
        if m not in pcs and not hw.get("pcs_busy") and hw.get("avail_ok") is not False:
            return f"pc_sampling_{m}"
    if (" --spm " in o or " --spm-beta-enabled " in o) and not hw.get("spm") and hw.get("avail_ok") is not False:
        return "spm"
    if " --att " in o and not hw.get("att"):
        return "thread_trace"
    if env.get("HSA_XNACK") == "1" and not hw.get("xnack"):
        return "xnack"
    return ""


def summarize(out: Path, text: str) -> str:  # noqa: C901 - one branch per file kind
    """files[...] kernels[...] errors=N done=B of one output directory and the run's console."""
    parts, kern = [], collections.Counter()
    for f in sorted(out.rglob("*")) if out.exists() else []:
        if not f.is_file():
            continue
        name = re.sub(r"^.*?run_", "", f.name)
        if f.suffix == ".csv":
            with open(f, newline="", errors="replace") as fh:
                rows = list(csv.DictReader(fh))
            parts.append(f"{name}:{len(rows)}")
            if name.endswith("kernel_trace.csv"):
                for r in rows:
                    kern[re.sub(r"\(.*", "", r.get("Kernel_Name") or "").replace("void ", "")] += 1
            if name.endswith("counter_collection.csv"):
                parts[-1] += f"(dispatches={len({r.get('Dispatch_Id') for r in rows})})"
        elif f.suffix == ".db":
            try:
                db = sqlite3.connect(f)
                n: dict = {}
                for view in ("memory_copies", "memory_allocations", "scratch_memory"):
                    with contextlib.suppress(sqlite3.Error):
                        n[view] = db.execute(f"select count(*) from {view}").fetchone()[0]  # nosec B608 - fixed names
                try:
                    for nm, c in db.execute("select name, count(*) from kernels group by name"):
                        kern[re.sub(r"\(.*", "", nm).replace("void ", "")] += c
                    cats = db.execute("select category, count(*) from regions group by category").fetchall()
                    n["regions"] = "/".join(f"{c}:{k}" for c, k in cats)
                except sqlite3.Error:
                    pass
                for tbl in ("rocpd_pmc_event", "rocpd_sample", "pc_samples"):
                    with contextlib.suppress(sqlite3.Error):
                        n[tbl] = db.execute(f"select count(*) from {tbl}").fetchone()[0]  # nosec B608 - fixed names
                parts.append(f"{name}:" + ",".join(f"{k}={v}" for k, v in n.items()))
            except sqlite3.Error:
                parts.append(f"{name}:db_error")
        else:
            parts.append(f"{name}:{-(-f.stat().st_size // 1024)}KB")
    errs = [
        x
        for x in text.splitlines()
        if (re.match(r"^[EF]\d{4} ", x) or "Traceback" in x or ("error" in x.lower() and "rocprof" in x.lower()))
        and "Opened result file" not in x
    ]
    kstr = " ".join(f"{k}={v}" for k, v in sorted(kern.items()) if k.startswith("k_") or "copyBuffer" in k)
    first = " first=" + errs[0][:160] if errs else ""
    return f"files[{' '.join(parts)}] kernels[{kstr}] errors={len(errs)}{first} done={'DONE' in text}"


def drop_big(d: Path, limit: int = 2 << 20) -> None:
    if os.environ.get("ROCM_TEST_PROFILER_KEEP_OUTPUTS") == "1" or not d.exists():
        return
    for f in d.rglob("*"):
        if f.is_file() and f.stat().st_size > limit:
            f.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocprofv3", required=True)
    ap.add_argument("--app", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpus", required=True)
    ap.add_argument("--hw-profile", required=True)
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    hw = json.loads(a.hw_profile)
    cfgs = configs(a.gpus)
    for name in a.names or list(cfgs):
        opts, envx = cfgs[name]
        u = unsupported(opts, envx, hw)
        if u:
            print(f"feat {name} skipped=unsupported({u})", flush=True)
            continue
        d = Path(a.out) / name
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        od = d / "out"
        env = {**os.environ, "ROCR_VISIBLE_DEVICES": a.gpus, "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1", **envx}
        t0 = time.time()
        with open(d / "app.log", "w") as fh:
            try:
                rc = subprocess.run(
                    [a.rocprofv3, *opts, "-d", str(od), "-o", "run", "--", a.app],
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    env=env,
                    timeout=600,
                    check=False,
                ).returncode
            except subprocess.TimeoutExpired:
                rc = 137
        wall = round(time.time() - t0, 2)
        text = (d / "app.log").read_text(errors="replace")
        print(f"feat {name} rc={rc} wall_s={wall} {summarize(od, text)} summary_bytes=-", flush=True)
        drop_big(od)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

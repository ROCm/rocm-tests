# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which child processes get profiled when the parent runs under rocprofv3? Node side.

  bm_children.py --rocm R --out O --gpu G --hw HW.json --bin BUILD_DIR [--style pid|fixed]

``pid`` writes each process to ``<dir>/<pid>/``; ``fixed`` uses one directory for all processes (``-d <dir> -o run``),
which makes processes write over each other's files. Per child style (exec, exec_noenv, exec_exit, fork_clean,
fork_after_hip) and mode (kernel, kernel_legacy, sys) prints the programs' PARENT/CHILD lines, the run's exit status
(``  RUN case= mode= rc=``; ``  BARE case= rc=`` for the runs without a profiler) and one
``  TRACE pid=<p> records=<n> parent_kernel=<n> child_kernel=<n>`` line per trace file.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re

import labcommon as lc


def count_by_pid(root: Path, subs: list[str]) -> None:
    files = sorted(root.rglob("*kernel_trace.csv")) if root.is_dir() else []
    seen = set()
    for f in files:
        prefix = f.name.split("_")[0]
        pid = prefix if prefix.isdigit() else f.parent.name
        seen.add(f.parent)
        rows = lc.csv_rows(f)
        parts = [f"pid={pid}", f"records={len(rows)}"] + [
            f"{s}={sum(s in (r.get('Kernel_Name') or '') for r in rows)}" for s in subs
        ]
        lc.log("  TRACE " + " ".join(parts))
    if root.is_dir():
        for d in sorted({p.parent for p in root.rglob("*") if p.is_file()} - seen):
            lc.log(f"  NO_KERNEL_TRACE dir={d.relative_to(root)} files={sorted(x.name for x in d.iterdir())[:4]}")
    if not files:
        lc.log("  no kernel_trace.csv at all")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--hw")
    ap.add_argument("--bin", required=True)
    ap.add_argument("--style", default="pid", choices=("pid", "fixed"))
    ap.add_argument("--tools")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    b = f"{a.bin}/mp_children"
    if not os.access(b, os.X_OK):
        lc.log(f"LAB_INFRA_ERROR missing_binary={b}")
        return 1
    env = lc.base_env(a.rocm, a.gpu)
    v3 = f"{a.rocm}/bin/rocprofv3"
    lc.log("=== bare controls (no profiler)")
    for c in ("fork_clean", "fork_after_hip", "exec"):
        rc, so, se = lc.capture([b, c], env=env, timeout=60)
        for x in (so + se).splitlines():
            if re.match(r"^(CHILD|PARENT reaped)", x):
                lc.log(f"  {c}: {x}")
        lc.log(f"  BARE case={c} rc={rc}")
    for c in ("exec", "exec_noenv", "exec_exit", "fork_clean", "fork_after_hip"):
        for m in ("kernel", "kernel_legacy", "sys"):
            e = dict(env, ROCPROFILER_QUEUE_INTERPOSITION="0") if m == "kernel_legacy" else env
            flag = "--sys-trace" if m == "sys" else "--kernel-trace"
            d = out / a.style / f"{c}-{m}"
            lc.rm(d)
            o = ["-d", f"{d}/%pid%"] if a.style == "pid" else ["-d", str(d), "-o", "run"]
            lc.log(f"=== case={c} mode={m} output={a.style}")
            rc, so, se = lc.capture([v3, flag, "--output-format", "csv", *o, "--", b, c], env=e, timeout=90)
            shown = [x for x in (so + se).splitlines() if re.search(r"^(PARENT|CHILD)|error|Error|fault|terminate", x)]
            for x in shown[:12]:
                lc.log(f"  {x}")
            lc.log(f"  RUN case={c} mode={m} rc={rc}")
            count_by_pid(d, ["parent_kernel", "child_kernel"])
            lc.drop_out(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

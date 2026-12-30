# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""HIP graph tracing: completeness against graph size, out-of-order completion, per-node cost, node side.

  bm_graph.py --rocm R --out O --gpu G --bin BUILD_DIR [--tools DIR]

Per mode (bare, kernel, kernel_legacy, sys, sys_inline, pmc) and graph shape prints
``<mode> <shape> <args> | <graph_bench GRAPH line> | <check>``; the check counts the kernel-trace records per graph
kernel against the launches graph_bench reports (``records= expected= missing= end<=start= ...``) or says
``NO_TRACE``, then the run's exit status ``rc=<rc>``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import statistics
import tempfile

import labcommon as lc

MODES = ("bare", "kernel", "kernel_legacy", "sys", "sys_inline", "pmc")


def trace_check(path: Path, expected: int) -> str:
    """Records per kernel name, missing count, records with end <= start, and duration stats for g_slow / g_fast (the
    out-of-order case: g_slow about 20 ms, g_fast well under 1 ms)."""
    rows = [
        r
        for r in lc.csv_rows(path)
        if (r.get("Kernel_Name") or "").split("(")[0].strip() in ("g_chain", "g_fast", "g_slow")
    ]
    by: dict = {}
    bad = 0
    dur: dict = {}
    for r in rows:
        name = r["Kernel_Name"].split("(")[0].strip()
        s, e = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
        by[name] = by.get(name, 0) + 1
        if e <= s:
            bad += 1
        dur.setdefault(name, []).append((e - s) / 1e6)
    parts = [f"records={len(rows)}", f"expected={expected}", f"missing={expected - len(rows)}", f"end<=start={bad}"]
    parts += [f"{k}={v}" for k, v in sorted(by.items())]
    for k in ("g_slow", "g_fast"):
        if k in dur:
            d = dur[k]
            parts.append(f"{k}_ms[min/med/max]={min(d):.3f}/{statistics.median(d):.3f}/{max(d):.3f}")
            if k == "g_fast":
                parts.append(f"g_fast_over_1ms={sum(x > 1.0 for x in d)}")
            if k == "g_slow":
                parts.append(f"g_slow_under_15ms={sum(x < 15.0 for x in d)}")
    return " ".join(parts)


def main() -> int:  # noqa: C901 - one function per graph shape and mode, plus the crash lines
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--bin", required=True)
    ap.add_argument("--tools")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    gb = f"{a.bin}/graph_bench"
    if not os.access(gb, os.X_OK):
        lc.log(f"LAB_INFRA_ERROR missing_binary={gb}")
        return 1
    env0 = lc.base_env(a.rocm, a.gpu)
    v3 = f"{a.rocm}/bin/rocprofv3"
    t = Path(tempfile.mkdtemp(dir=out))
    tr = str(t / "t")

    def prefix(m: str) -> tuple[list[str], dict]:
        csv = ["--output-format", "csv", "-d", tr, "-o", "run", "--"]
        return {
            "bare": ([], env0),
            "kernel": ([v3, "--kernel-trace", *csv], env0),
            "kernel_legacy": ([v3, "--kernel-trace", *csv], dict(env0, ROCPROFILER_QUEUE_INTERPOSITION="0")),
            "sys": ([v3, "--sys-trace", *csv], env0),
            "sys_inline": ([v3, "--sys-trace", "--hip-graph-trace", "False", "--hip-event-trace", "False", *csv], env0),
            "pmc": ([v3, "--pmc", "SQ_WAVES", "--kernel-trace", *csv], env0),
        }[m]

    def one(m: str, *args: str) -> None:
        p, env = prefix(m)
        rc, so, se = lc.capture([*p, gb, *args], env=env, timeout=600)
        line = next((x for x in so.splitlines() if x.startswith("GRAPH")), "")
        exp = re.search(r"launched=(\d+)", line)
        chk = ""
        if m != "bare":
            f = lc.find_first(tr, "*kernel_trace.csv")
            chk = trace_check(f, int(exp.group(1))) if f and exp else "NO_TRACE"
        rest = line[len("GRAPH ") :] if line.startswith("GRAPH ") else line
        lc.log(f"{m} {' '.join(args)} | {rest} | {chk} rc={rc}")
        if rc != 0:  # keep where it died: the crash's signature can then be matched
            for x in lc.crash_lines(so + "\n" + se):
                lc.log(f"  crash: {x}")
        if lc.keep_outputs() and Path(tr).is_dir():
            Path(tr).rename(t / f"{m}_{'_'.join(args)}")
        else:
            lc.rm(tr)

    lc.log("=== chain graphs: completeness vs size (replays scaled so each run has ~16k kernels)")
    for k in (64, 256, 512, 1024, 2048):
        r = max(16, 16384 // k)
        for m in MODES:
            one(m, "chain", str(k), str(r))
    lc.log("=== eager control (same kernels launched one by one)")
    for m in MODES:
        one(m, "eager", "256", "64")
    lc.log("=== out-of-order: 1 slow + 63 independent fast nodes per graph, 50 replays")
    for m in MODES:
        one(m, "ooo", "50")
    if not lc.keep_outputs():
        lc.rm(t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

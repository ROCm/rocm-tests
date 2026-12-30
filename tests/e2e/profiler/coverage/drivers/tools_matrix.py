# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Coverage of the other ROCm profiling tools and of two tools in one process, with feat_app, node side.

  tools_matrix.py --rocm R --out O --gpu G --app feat_app [case names...]

Each case runs in ``O/<name>`` and prints ``tool <name> rc=<exit> wall_s=<s> app_runs=<EXPECT lines> files=<n>
bytes=<KB>KB types=[ext:count ...] kernels[...] (one per rocpd database) errors=<n> first_error=[...]
missing_module=[...]``.
"""

from __future__ import annotations

import argparse
import collections
import os
from pathlib import Path
import re
import time

import labcommon as lc

ERR = re.compile(r"^[EF][0-9]{4} |Traceback|\[error\]|ERROR")
MISSING = re.compile(r"No module named '[^']+'|[A-Za-z0-9_]+ module not found|Failed to import the amdsmi")
SYSBASE = "ROCPROFSYS_USE_ROCPD=1"


class Matrix:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.env = lc.base_env(a.rocm, a.gpu)
        self.env["PYTHONPATH"] = f"{a.rocm}/share/amd_smi"

    def run(self, name: str, *argv: str) -> Path | None:
        if self.a.only and name not in self.a.only:
            return None
        d = lc.fresh_dir(self.out / name)
        words = list(argv)
        env = self.env
        while words and "=" in words[0] and not words[0].startswith("-") and "/" not in words[0].split("=")[0]:
            env = lc.with_env(env, words.pop(0))
        t0 = time.time()
        rc = lc.run(words, env=env, timeout=1800, cwd=d, out=d / "run.log")
        wall = lc.wall_since(t0, 1)
        txt = lc.read(d / "run.log")
        files = [f for f in d.rglob("*") if f.is_file()]
        kb = sum(-(-f.stat().st_size // 1024) for f in files)
        types = collections.Counter(f.name.rsplit(".", 1)[1] for f in files if "." in f.name)
        counts = ""
        for db in sorted(d.rglob("*.db"))[:3]:
            m = re.search(r"kernels\[[^\]]*\]", lc.feat_summary(db.parent, "/dev/null"))
            counts += f" {m.group(0) if m else ''}"
        errs = [x for x in txt.splitlines() if ERR.search(x)]
        first = errs[0][:140] if errs and "Opened result" not in errs[0] else ""
        miss = MISSING.search(txt)
        tstr = " ".join(f"{k}:{v}" for k, v in sorted(types.items()))
        lc.log(
            f"tool {name} rc={rc} wall_s={wall} app_runs={lc.count_lines(txt, r'^EXPECT')} files={len(files)} "
            f"bytes={kb}KB types=[{tstr} ]{counts} errors={len(errs)} first_error=[{first}] "
            f"missing_module=[{miss.group(0) if miss else ''}]"
        )
        return d


def first_db(d: Path | None) -> str:
    hit = lc.find_first(d, "*.db") if d else None
    return str(hit) if hit else ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--app", required=True)
    ap.add_argument("only", nargs="*")
    a = ap.parse_args()
    if not os.access(a.app, os.X_OK):
        lc.log(f"LAB_INFRA_ERROR missing_binary={a.app}")
        return 1
    Path(a.out).mkdir(parents=True, exist_ok=True)
    m = Matrix(a)
    b, out = a.app, Path(a.out)
    # rocpd post-processing on fresh databases
    db = first_db(m.run("rocpd_make", "rocprofv3", "--sys-trace", "-d", "db", "-o", "run", "--", b))
    if not db:
        db = first_db(out / "rocpd_make")
    db2 = first_db(m.run("rocpd_make2", "rocprofv3", "--kernel-trace", "-d", "db", "-o", "run", "--", b))
    if not db2:
        db2 = first_db(out / "rocpd_make2")
    m.run("rocpd_csv", "rocpd", "convert", "-i", db, "--output-format", "csv", "-d", "out")
    m.run("rocpd_pftrace", "rocpd", "convert", "-i", db, "--output-format", "pftrace", "-d", "out")
    m.run("rocpd_otf2", "rocpd", "convert", "-i", db, "--output-format", "otf2", "-d", "out")
    m.run("rocpd_summary", "rocpd", "summary", "-i", db)
    m.run("rocpd_merge", "rocpd", "merge", "-i", db, db2, "-o", "merged")
    m.run("rocpd_query", "rocpd", "query", "-i", db, "--query", "select name, count(*) from kernels group by name")
    # rocprof-compute, and the program alone (the unprofiled wall time the rocprof-compute runs are compared with)
    m.run("app_base", b)
    m.run("rc_list", "rocprof-compute", "profile", "--list-sets")
    m.run("rc_default", "rocprof-compute", "profile", "-n", "feat", "--no-roof", "--", b)
    m.run("rc_roofline", "rocprof-compute", "profile", "-n", "feat_roof", "--roof-only", "--", b)
    m.run("rc_kernel_filter", "rocprof-compute", "profile", "-n", "feat_k", "--no-roof", "-k", "k_scratch", "--", b)
    m.run(
        "rc_iter_mux", "rocprof-compute", "profile", "-n", "feat_mux", "--no-roof", "--iteration-multiplexing", "--", b
    )
    w = sorted(p for p in (out / "rc_default").glob("**/*") if p.is_dir() and "workloads" in str(p))
    if w and len(w[-1].relative_to(out / "rc_default").parts) <= 3:
        m.run("rc_analyze", "rocprof-compute", "analyze", "-p", str(w[-1]))
    # rocprof-sys
    m.run("rs_presets", "rocprof-sys-run", "--list-presets")
    m.run("rs_trace", SYSBASE, "rocprof-sys-run", "--rocm=hip,kernel,memory", "-T", "-o", "out", "--", b)
    m.run("rs_sample", SYSBASE, "rocprof-sys-run", "--cpu", "-S", "-o", "out", "--", b)
    m.run("rs_gpu_metrics", SYSBASE, "rocprof-sys-run", "--gpu", "-o", "out", "--", b)
    m.run("rs_sample_tool", SYSBASE, "rocprof-sys-sample", "--", b)
    inst = out / "feat_app.inst"
    m.run("rs_instrument", "rocprof-sys-instrument", "-o", str(inst), "--", b)
    if os.access(inst, os.X_OK):
        m.run("rs_run_instrumented", SYSBASE, "rocprof-sys-run", "-o", "out", "--", str(inst))
    elif not a.only or "rs_run_instrumented" in a.only:
        last = [x for x in lc.read(out / "rs_instrument" / "run.log").splitlines() if x.strip()][-1:]
        why = f"no_instrumented_binary({inst}) instrument_last_line=[{''.join(last)[:200]}]"
        lc.log(f"tool rs_run_instrumented skipped={why}")
    m.run("rs_causal", "rocprof-sys-causal", "--", b)
    # two tools in one process
    m.run(
        "two_v3_outer_sys_inner",
        SYSBASE,
        "rocprofv3",
        "--kernel-trace",
        "-d",
        "v3",
        "-o",
        "run",
        "--",
        "rocprof-sys-run",
        "--rocm=kernel",
        "-o",
        "sys",
        "--",
        b,
    )
    m.run(
        "two_sys_outer_v3_inner",
        SYSBASE,
        "rocprof-sys-run",
        "--rocm=kernel",
        "-o",
        "sys",
        "--",
        "rocprofv3",
        "--kernel-trace",
        "-d",
        "v3",
        "-o",
        "run",
        "--",
        b,
    )
    m.run(
        "two_v3_twice",
        "rocprofv3",
        "--kernel-trace",
        "-d",
        "outer",
        "-o",
        "run",
        "--",
        "rocprofv3",
        "--memory-copy-trace",
        "-d",
        "inner",
        "-o",
        "run",
        "--",
        b,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

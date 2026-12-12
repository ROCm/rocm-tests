# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Cost of thread trace on the traced dispatch, and of SPM on the whole run, node side.

  att_spm_cost.py --rocm R --out O --gpu G --hw HW.json --app feat_app

Three rounds; per round thread trace of k_compute with the default and the every-SE mask (``att mode=<m> run<r> ...
traced_dispatch_us= other_median_us= ratio=``) and a kernel-trace run (``spm mode=kt run<r> rc= wall_s=``); one SPM run
(SPM-capable counters SQ_WAVES, SQ_BUSY_CYCLES) in the first round only (SPM sessions are kept few).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import statistics
import time

import labcommon as lc

SPM = (
    "--kernel-trace --spm-beta-enabled --spm SQ_WAVES SQ_BUSY_CYCLES --spm-sample-interval 8192 "
    "--spm-sample-interval-unit sclk_cycles"
)


def grid(x: dict) -> int:
    """Work-items of the dispatch: Grid_Size_X/Y/Z (current CSV), Grid_Size (older builds)."""
    if "Grid_Size_X" in x:
        return int(x["Grid_Size_X"]) * int(x.get("Grid_Size_Y") or 1) * int(x.get("Grid_Size_Z") or 1)
    return int(x["Grid_Size"])


def att_line(f: Path | None, m: str, r: int, rc: int) -> str:
    rows = [x for x in lc.csv_rows(f) if x["Kernel_Name"].startswith("k_compute") and grid(x) > 64]
    if len(rows) < 6:
        return f"att mode={m} run{r} rc={rc if rc != 0 else 'no_trace'} k_compute_rows={len(rows)}"
    d = sorted((int(x["Dispatch_Id"]), int(x["End_Timestamp"]) - int(x["Start_Timestamp"])) for x in rows)
    first = d[0][1]
    mid = statistics.median(v for _, v in d[5:])
    return (
        f"att mode={m} run{r} rc={rc} traced_dispatch_us={first / 1e3:.1f} other_median_us={mid / 1e3:.1f} "
        f"ratio={first / mid:.1f}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--hw")
    ap.add_argument("--app", required=True)
    a = ap.parse_args()
    hw = lc.Hw(a.hw)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = lc.base_env(a.rocm, a.gpu)
    v3 = f"{a.rocm}/bin/rocprofv3"
    if not os.access(a.app, os.X_OK):
        lc.log(f"LAB_INFRA_ERROR missing_binary={a.app}")
        return 1
    for r in (1, 2, 3):
        for m in ("default", "full"):
            d = out / f"att_{m}_r{r}"
            lc.rm(d)
            x = ["--att-shader-engine-mask", hw.se_all] if m == "full" else []
            argv = [v3, "--att", *x, "--kernel-trace", "-f", "csv", "--kernel-include-regex", "k_compute"]
            rc = lc.run([*argv, "-d", str(d), "-o", "run", "--", a.app], env=env, timeout=1800, out=f"{d}.log")
            try:
                lc.log(att_line(lc.find_first(d, "*kernel_trace.csv"), m, r, rc))
            except (KeyError, ValueError) as e:
                # a CSV without the expected columns gives no ratio (the oracle reports it as not measured)
                lc.log(f"att_parse_error mode={m} run{r} rc={rc} {type(e).__name__}:{e}")
            lc.drop_out(d)
        for m in ("kt", "spm"):
            d = out / f"spm_{m}_r{r}"
            lc.rm(d)
            opts = SPM if m == "spm" else "--kernel-trace"
            if m == "spm":
                if r != 1:
                    continue
                u = hw.unsupported(opts)
                if u:
                    lc.log(f"spm mode={m} run{r} skipped=unsupported({u})")
                    continue
            t0 = time.time()
            rc = lc.run(
                [v3, *opts.split(), "-d", str(d), "-o", "run", "--", a.app], env=env, timeout=1800, out=f"{d}.log"
            )
            wall = lc.wall_since(t0)
            dbs = sorted(d.rglob("*.db")) if d.is_dir() else []
            mb = " ".join(str(-(-f.stat().st_size // (1 << 20))) for f in dbs)
            lc.log(f"spm mode={m} run{r} rc={rc} wall_s={wall} db_mb={mb}")
            if m == "spm":
                lc.spm_after()
            lc.drop_out(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

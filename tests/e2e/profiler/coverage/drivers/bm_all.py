# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Counter-collection cost with a kernel filter, and co-dependent kernels filtered out of counter collection, node side.

  bm_all.py --rocm R --out O --gpu G --hw HW.json --bin BUILD_DIR [cumask] [codep]

cumask: cumask_filter_bench without a profiler, under --pmc, and under --pmc with --kernel-include-regex on its few
target kernels, 3 runs each (``filter <mode> run<r> <total line>``). codep: two co-dependent kernels (one waits for a
flag the other sets, giving up after 5 s) without a profiler, under --pmc, and with both filtered out of counter
collection as documented (CLI regex, input file), 2 runs each (``codep <mode> run<r> rc= <RESULT line>``).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile

import labcommon as lc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--hw")
    ap.add_argument("--bin", required=True)
    ap.add_argument("phases", nargs="*")
    a = ap.parse_args()
    out, b = Path(a.out), a.bin
    out.mkdir(parents=True, exist_ok=True)
    env = lc.base_env(a.rocm, a.gpu)
    v3 = f"{a.rocm}/bin/rocprofv3"
    shm = lc.SHM
    for ph in a.phases or ["cumask", "codep"]:
        if ph == "cumask":
            app = f"{b}/cumask_filter_bench"
            if not os.access(app, os.X_OK):
                lc.log(f"LAB_INFRA_ERROR missing_binary={app}")
                return 1
            t = tempfile.mkdtemp(prefix=f"rpo_f_{a.gpu}_", dir=shm)
            for m in ("none", "pmc", "pmc_filter"):
                pre = {
                    "none": [],
                    "pmc": [v3, "--pmc", "SQ_WAVES", "--output-format", "csv", "-d", t, "--"],
                    "pmc_filter": [
                        v3,
                        "--pmc",
                        "SQ_WAVES",
                        "--kernel-include-regex",
                        "target_kernel",
                        "--output-format",
                        "csv",
                        "-d",
                        t,
                        "--",
                    ],
                }[m]
                for r in (1, 2, 3):
                    rc, so, _ = lc.capture([*pre, app, "filter"], env=env, timeout=1200)
                    total = " ".join(x for x in so.splitlines() if "total" in x)
                    lc.log(f"filter {m} run{r} {total}")
            lc.rm(t)
        elif ph == "codep":
            app = f"{b}/c08_codependent"
            if not os.access(app, os.X_OK):
                lc.log(f"LAB_INFRA_ERROR missing_binary={app}")
                return 1
            inp = out / "codep_input.json"
            inp.write_text('{"jobs": [{"pmc": ["SQ_WAVES"], "kernel_include_regex": "no_such_kernel"}]}\n')
            t = tempfile.mkdtemp(prefix=f"rpo_c_{a.gpu}_", dir=shm)
            for m in ("none", "pmc", "pmc_filter_cli", "pmc_filter_input"):
                csv = ["--output-format", "csv", "-d", t, "--"]
                pre = {
                    "none": [],
                    "pmc": [v3, "--pmc", "SQ_WAVES", *csv],
                    "pmc_filter_cli": [v3, "--pmc", "SQ_WAVES", "--kernel-include-regex", "no_such_kernel", *csv],
                    "pmc_filter_input": [v3, "-i", str(inp), *csv],
                }[m]
                for r in (1, 2):
                    log_path = out / f"codep_{m}_r{r}.log"
                    rc = lc.run([*pre, app, "5"], env=env, timeout=120, out=log_path)
                    res = next((x for x in lc.read(log_path).splitlines() if "RESULT" in x), "")
                    lc.log(f"codep {m} run{r} rc={rc} {res}")
            lc.rm(t)
    lc.log(f"bm_all done: {' '.join(a.phases)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Interface costs without and under the profiler, node side.

  bm_hyp.py --rocm R --out O --gpu G --hw HW.json --bin BUILD_DIR

Sections: HIP debug-logging cost (``log L=<0|7> mode=<bare|kt> run=<op> rc=<exit> BENCH ...``), start-up to first
kernel, memory-copy records against the program's own copy timing (``   memory_copy rows: N``), hipExtLaunchKernelGGL
event timing, and time per code-object load against modules loaded (``=== module load`` then
``   <mode>: rc=<exit> <LOAD values> UNLOAD modules=<n> failed=<k>``).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import time

import labcommon as lc


def main() -> int:  # noqa: C901 - one section per interface, in the order the oracle reads them
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--hw")
    ap.add_argument("--bin", required=True)
    a = ap.parse_args()
    out, b = Path(a.out), a.bin
    out.mkdir(parents=True, exist_ok=True)
    for p in ("api_overhead_bench", "hyp_copy_timing", "hyp_ext_event_timing", "hyp_startup", "hyp_module_load"):
        if not os.access(f"{b}/{p}", os.X_OK):
            lc.log(f"LAB_INFRA_ERROR missing_binary={b}/{p}")
            return 1
    env = lc.base_env(a.rocm, a.gpu)
    v3 = f"{a.rocm}/bin/rocprofv3"
    t = str(out / "t")
    kt = [v3, "--kernel-trace", "-d", t, "-o", "run", "--"]

    def grep(text: str, rx: str, join: str = " ") -> str:
        return join.join(x for x in text.splitlines() if re.search(rx, x))

    lc.log("=== AMD_LOG_LEVEL cost (stderr redirected to a file, synchronous path)")
    for level in ("0", "7"):
        for m in ("bare", "kt"):
            pre = kt if m == "kt" else []
            for op in (["launch", "100000"], ["launch_sync", "20000"]):
                e = dict(env, AMD_LOG_LEVEL=level)
                err = out / f"log_L{level}_{m}.err"
                rc, so, se = lc.capture([*pre, f"{b}/api_overhead_bench", *op], env=e, timeout=1200)
                err.write_text(se)
                lc.log(f"log L={level} mode={m} run={op[0]} rc={rc} {grep(so, 'BENCH')}")
                lc.rm(t)
    e = dict(env, AMD_LOG_LEVEL="7", AMD_LOG_LEVEL_FILE=str(out / "clr_async.log"))
    rc, so, _ = lc.capture([f"{b}/api_overhead_bench", "launch", "100000"], env=e, timeout=1200)
    lc.log(f"log L=7 mode=bare_logfile_async run=launch rc={rc} {grep(so, 'BENCH')}")
    for f in ("log_L7_bare.err", "log_L7_kt.err"):
        p = out / f
        lc.log(f"   stderr bytes {p.stat().st_size if p.exists() else 0} {p}")
    for p in out.glob("*.err"):
        lc.rm(p)
    for p in out.glob("clr_async.log*"):
        lc.rm(p)

    lc.log("=== start-up to first kernel")
    for r in (1, 2, 3):
        for m in ("bare", "kt", "sys"):
            pre = {"bare": [], "kt": kt, "sys": [v3, "--sys-trace", "-d", t, "-o", "run", "--"]}[m]
            t0 = time.time()
            _rc, so, se = lc.capture([*pre, f"{b}/hyp_startup"], env=env, timeout=600)
            lc.log(f"startup run={r} mode={m} {grep(so + se, 'STARTUP')} wall_s={time.time() - t0:.2f}")
            lc.rm(t)
    strace = lc.which("strace", env)
    if strace:
        st = out / "st_kt.txt"
        lc.run(
            [strace, "-f", "-qq", "-T", "-X", "raw", "-e", "trace=ioctl", "-o", str(st), *kt, f"{b}/hyp_startup"],
            env=env,
            timeout=600,
        )
        lc.rm(t)
        vals = [
            float(m.group(1))
            for x in lc.read(st).splitlines()
            if "0xc0204b08" in x
            for m in [re.search(r"<([0-9.]+)>", x)]
            if m
        ]
        lc.log(f"   CREATE_EVENT under strace: n={len(vals)} total_ms={sum(vals) * 1000:.1f}")
        lc.rm(st)

    lc.log("=== memory-copy records and HIP copy timing")
    _rc, so, _ = lc.capture([f"{b}/hyp_copy_timing"], env=env, timeout=600)
    lc.log(f"   bare: {so.strip()}")
    for tag, opt, d in (("memory_copy", "--memory-copy-trace", "mc"), ("sys-trace memory_copy", "--sys-trace", "mc2")):
        rc, so, _ = lc.capture(
            [v3, opt, "--output-format", "csv", "-d", str(out / d), "-o", "run", "--", f"{b}/hyp_copy_timing"],
            env=env,
            timeout=600,
        )
        label = "memory-copy-trace" if tag == "memory_copy" else "sys-trace"
        for x in so.splitlines():
            lc.log(f"   {label}: {x}")
        f = lc.find_first(out / d, "*memory_copy_trace.csv")
        lc.log(f"   {tag} rows: {len(lc.csv_rows(f)) if f else ''} (21 issued) rc={rc}")
    lc.rm(out / "mc", out / "mc2")

    lc.log("=== hipExtLaunchKernelGGL event timing of a 50 ms kernel")
    _rc, so, _ = lc.capture([f"{b}/hyp_ext_event_timing"], env=env, timeout=600)
    lc.log(f"   bare:   {' '.join(so.splitlines())}")
    _rc, so, _ = lc.capture([*kt, f"{b}/hyp_ext_event_timing"], env=env, timeout=600)
    lc.log(f"   inline: {grep(so, ' ms')}")
    lc.rm(t)
    _rc, so, _ = lc.capture(
        [*kt, f"{b}/hyp_ext_event_timing"], env=dict(env, ROCPROFILER_QUEUE_INTERPOSITION="0"), timeout=600
    )
    lc.log(f"   legacy: {grep(so, ' ms')}")
    lc.rm(t)

    lc.log("=== module load: per-module load time vs modules loaded (200 kernels per module)")
    for m in ("bare", "kt"):
        pre = kt if m == "kt" else []
        rc, so, _ = lc.capture([*pre, f"{b}/hyp_module_load", f"{b}/k200.hsaco", "800"], env=env, timeout=1200)
        vals = " ".join(x[len("LOAD ") :] if x.startswith("LOAD ") else x for x in so.splitlines() if "LOAD" in x)
        lc.log(f"   {m}: rc={rc} {vals}")
        lc.rm(t)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Full-node collectives with rccl-tests all_reduce_perf from the ROCm install, node side.

  gpu8_tests.py --rocm R --out O --ngpu N [cases...]

com01  all-reduce bus bandwidth sweep 8 B to 128 MiB (-e 256M, factor 4) per profiler mode: one discarded unprofiled
       warm-up run (run0), then 5 rounds of every mode in a seeded random order per round (seed
       ROCM_TEST_PROFILER_SEED, else the time; printed) (``com01 mode=<m> run<r> rc= records=<kernel>,<api>
       <size:busbw ...>``; records: the profiled run's kernel and traced API (HIP, HSA, RCCL) records)
at05   attach and detach (rocprofv3 --attach, kernel trace) while a full-node all-reduce runs; the all-reduce runs as
       root like the attach (``at05 run<r> target_found= attach_rc= target_rc= kernels=``)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile
import time

import labcommon as lc
import trace_records

COM01_MODES = {
    "none": None,
    "kernel": ["--kernel-trace"],
    "rccl": ["--rccl-trace"],
    "kernel_rccl": ["--kernel-trace", "--rccl-trace"],
    "sys": ["--sys-trace"],
}
COM01_ROUNDS = 5


def record_counts(d: Path) -> str:
    """'<kernel>,<api>' records of a profiled run's output (the first readable format)."""
    rec = trace_records.records(d)
    fmt = next((rec[f] for f in ("rocpd", "csv", "json") if rec.get(f) and not rec[f].get("unreadable")), {})
    return f"{int(fmt.get('kernel', 0))},{int(fmt.get('api', 0))}"


def busbw(f: Path) -> str:
    out = []
    for x in lc.read(f).splitlines():
        p = x.split()
        if len(p) >= 8 and re.match(r"^ +[0-9]+ +[0-9]+ +(float|half|bfloat16)", x):
            out.append(f"{p[0]}:{p[7]}")
    return " ".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--hw")
    ap.add_argument("--ngpu", default="")
    ap.add_argument("cases", nargs="*")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ng = a.ngpu or str(min(8, lc.visible_gpu_count()))
    env = lc.base_env(a.rocm)
    env["NCCL_DEBUG"] = "WARN"
    arp, v3 = f"{a.rocm}/bin/all_reduce_perf", f"{a.rocm}/bin/rocprofv3"
    shm = Path(tempfile.mkdtemp(prefix="c01_", dir=lc.SHM))
    for c in a.cases or ["com01", "at05"]:
        if c == "com01":
            seed = os.environ.get("ROCM_TEST_PROFILER_SEED") or str(time.time_ns() % 1_000_000)
            rng = random.Random(seed)  # nosec B311 - a run order, not a secret
            plan = [("none", 0)]
            for r in range(1, COM01_ROUNDS + 1):
                order = list(COM01_MODES)
                rng.shuffle(order)
                plan += [(m, r) for m in order]
            lc.log(f"com01 seed={seed} order={','.join(f'{m}:{r}' for m, r in plan)} (run0: warm-up, discarded)")
            for m, r in plan:
                opts = COM01_MODES[m]
                d = shm / "t"
                lc.rm(d)
                pre = [] if opts is None else [v3, *opts, "-d", str(d), "-o", "run", "--"]
                lf = out / f"com01_{m}_r{r}.log"
                rc = lc.run(
                    [*pre, arp, "-b", "8", "-e", "256M", "-f", "4", "-g", ng, "-n", "50", "-w", "10", "-c", "0"],
                    env=env,
                    timeout=900,
                    out=lf,
                )
                rec = record_counts(d) if opts is not None else "-"
                lc.log(f"com01 mode={m} run{r} rc={rc} records={rec} {busbw(lf)}")
            lc.rm(shm / "t")
        elif c == "at05":
            su = [
                *lc.sudo_prefix(),
                "env",
                f"PATH={env['PATH']}",
                f"LD_LIBRARY_PATH={env['LD_LIBRARY_PATH']}",
                "HSA_DISABLE_COREDUMP_ON_EXCEPTION=1",
                "NCCL_DEBUG=WARN",
            ]
            for r in (1, 2, 3):
                lf, d = out / f"at05_r{r}.log", out / f"at05_r{r}"
                lc.run([*lc.sudo_prefix(), "rm", "-rf", str(d)], env=env, timeout=120)
                start = time.time()
                f = open(lf, "w")  # noqa: SIM115 - closed below
                ap_ = subprocess.Popen(
                    [
                        *su,
                        "ROCP_TOOL_ATTACH=1",
                        "timeout",
                        "-s",
                        "KILL",
                        "900",
                        arp,
                        "-b",
                        "1M",
                        "-e",
                        "64M",
                        "-f",
                        "2",
                        "-g",
                        ng,
                        "-n",
                        "20000",
                        "-w",
                        "5",
                        "-c",
                        "0",
                    ],
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                )
                f.close()
                time.sleep(15)
                p = newest(f"{arp} -b 1M -e 64M")
                arc = 1
                if p:
                    arc = lc.run(
                        [
                            *su,
                            v3,
                            "--attach",
                            str(p),
                            "--attach-duration-msec",
                            "10000",
                            "--kernel-trace",
                            "--output-format",
                            "csv",
                            "-d",
                            str(d),
                            "-o",
                            "run",
                        ],
                        env=env,
                        timeout=300,
                        out=out / f"at05_r{r}_rocprofv3.log",
                    )
                rc = lc.shell_rc(ap_.wait())
                script = f"find {d} -name '*kernel_trace.csv' | while read f; do tail -n +2 \"$f\" | wc -l; done"
                _rc, so, _ = lc.capture([*lc.sudo_prefix(), "sh", "-c", script], env=env, timeout=300)
                n = sum(int(x) for x in so.split() if x.isdigit())
                lc.log(
                    f"at05 run{r} target_owner=root target_found={1 if p else 0} attach_rc={arc} target_rc={rc} "
                    f"elapsed={int(time.time() - start)}s kernels={n} sizes_done={len(busbw(lf).split())}"
                )
                if not lc.keep_outputs():
                    lc.run([*lc.sudo_prefix(), "rm", "-rf", str(d)], env=env, timeout=120)
        lc.log(f"[{time.strftime('%H:%M:%S')}] case {c} done")
    lc.rm(shm)
    return 0


def newest(prefix: str) -> int | None:
    best = None
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            cmd = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            start = int((p / "stat").read_text().rsplit(")", 1)[1].split()[19])
        except (OSError, IndexError, ValueError):
            continue
        if cmd.startswith(prefix) and (best is None or start > best[0]):
            best = (start, int(p.name))
    return best[1] if best else None


if __name__ == "__main__":
    raise SystemExit(main())

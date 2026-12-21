# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Full-node collectives with rccl-tests all_reduce_perf from the ROCm install, node side.

  gpu8_tests.py --rocm R --out O --ngpu N [cases...]

com01  all-reduce bus bandwidth sweep 8 B to 128 MiB (-e 256M, factor 4) per profiler mode: one discarded unprofiled
       warm-up run (run0), then 5 rounds of every mode in a seeded random order per round (seed
       ROCM_TEST_PROFILER_SEED, else the time; printed), and one more round while any interval from 32 MiB
       straddles the 5% limit (``straddling``), up to 8 rounds (ROCM_TEST_PROFILER_MAX_ROUNDS sets the cap)
       (``com01 mode=<m> run<r> rc= records=<kernel>,<api> <size:busbw ...>``; records: the profiled run's kernel
       and traced API (HIP, HSA, RCCL) records)
at05   attach and detach (rocprofv3 --attach, kernel trace) while a full-node all-reduce runs; the all-reduce runs as
       root like the attach (``at05 run<r> target_found= attach_rc= target_rc= kernels=``)
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import random
import re
import statistics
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
COM01_ROUNDS = 5  # rounds always run; more while an interval straddles the limit, up to com01_cap()
COM01_EXTRA = 3  # default extra rounds (ROCM_TEST_PROFILER_MAX_ROUNDS on the node sets the cap instead)
COM01_LIMIT = 5.0
COM01_LARGE = 32 << 20
ALPHA = 0.05


def com01_cap() -> int:
    v = os.environ.get("ROCM_TEST_PROFILER_MAX_ROUNDS", "").strip()
    return max(COM01_ROUNDS, int(v)) if v.isdigit() else COM01_ROUNDS + COM01_EXTRA


def parse_busbw(text: str) -> dict:
    return {int(s): float(b) for s, b in re.findall(r"\b(\d+):([\d.]+)", text)}


def _t_two_sided(t: float, df: int) -> float:
    """P(|T| < t) for Student's t with integer degrees of freedom (the area's _rounds rule, copied: node side)."""
    th = math.atan(t / math.sqrt(df))
    c2, sn = math.cos(th) ** 2, math.sin(th)
    if df % 2:
        term, acc = math.cos(th), 0.0
        for k in range(1, (df - 1) // 2 + 1):
            acc += term
            term *= c2 * (2 * k) / (2 * k + 1)
        return 2.0 / math.pi * (th + sn * acc) if df > 1 else 2.0 / math.pi * th
    term, acc = 1.0, 0.0
    for k in range(1, df // 2 + 1):
        acc += term
        term *= c2 * (2 * k - 1) / (2 * k)
    return sn * acc


def t_quantile(p: float, df: int) -> float:
    lo, hi = 0.0, 1.0
    while _t_two_sided(hi, df) < 2 * p - 1:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        if _t_two_sided(mid, df) < 2 * p - 1:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def straddling(done: dict, looks: int) -> list[str]:
    """'<mode>@<MB>' for every profiled mode and message size from COM01_LARGE whose paired interval over the rounds
    so far straddles COM01_LIMIT: the controller's verdict rule (``_rounds``: Student-t on the per-round log ratios of
    the rate metric, level 1 - 0.05 / looks), so the driver runs another round exactly when the verdict would be
    INCONCLUSIVE. *done*: {(mode, round): (rc, {size: busbw})}."""
    base = {r: bw for (m, r), (rc, bw) in done.items() if m == "none" and r > 0 and rc == 0 and bw}
    if not base:
        return []
    sizes = sorted(s for s in set.intersection(*[set(b) for b in base.values()]) if s >= COM01_LARGE)
    conf = 1.0 - ALPHA / max(1, looks)
    out = []
    for m in COM01_MODES:
        if m == "none":
            continue
        for s in sizes:
            ds = [
                math.log(base[r][s] / bw[s])
                for (mm, r), (rc, bw) in sorted(done.items())
                if mm == m and rc == 0 and r in base and bw.get(s, 0) > 0 and base[r][s] > 0
            ]
            if len(ds) < 2:
                continue
            mean = statistics.fmean(ds)
            h = t_quantile(1 - (1 - conf) / 2, len(ds) - 1) * statistics.stdev(ds) / math.sqrt(len(ds))
            lo, hi = round(100 * (math.exp(mean - h) - 1), 3), round(100 * (math.exp(mean + h) - 1), 3)
            if lo <= COM01_LIMIT < hi:
                out.append(f"{m}@{s >> 20}MB[{lo}..{hi}]")
    return out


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
            cap = com01_cap()
            looks = cap - COM01_ROUNDS + 1
            lc.log(
                f"com01 seed={seed} rounds={COM01_ROUNDS}..{cap} looks={looks} (run0: warm-up, discarded; one more "
                f"round while an interval at {COM01_LARGE >> 20} MB or more straddles {COM01_LIMIT}%)"
            )
            done: dict = {}

            def one(m: str, r: int, done: dict = done) -> None:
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
                bw = busbw(lf)
                lc.log(f"com01 mode={m} run{r} rc={rc} records={rec} {bw}")
                done[(m, r)] = (rc, parse_busbw(bw))

            one("none", 0)
            for r in range(1, cap + 1):
                order = list(COM01_MODES)
                rng.shuffle(order)
                lc.log(f"com01 round{r} order={','.join(order)}")
                for m in order:
                    one(m, r)
                if r < COM01_ROUNDS:
                    continue
                band = straddling(done, looks)
                if not band:
                    break
                lc.log(
                    f"com01 round{r}: interval straddles the limit ({'; '.join(band[:4])})"
                    + (", one more round" if r < cap else ", round cap reached")
                )
            lc.rm(shm / "t")
        elif c == "at05":
            su = [*lc.sudo_prefix(), "env", *(f"{k}={v}" for k, v in root_env(env).items())]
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


def root_env(env: dict) -> dict:
    """The variables at05's root processes get (sudo keeps none of the caller's): the tools' paths and the case's GPU
    mask, so the root job stays on the GPUs the test reserved."""
    keep = {k: env[k] for k in ("PATH", "LD_LIBRARY_PATH", "ROCR_VISIBLE_DEVICES") if env.get(k)}
    return {**keep, "HSA_DISABLE_COREDUMP_ON_EXCEPTION": "1", "NCCL_DEBUG": "WARN"}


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

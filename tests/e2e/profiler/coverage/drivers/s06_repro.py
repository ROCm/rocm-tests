# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Kernel tracing switched on and off by --collection-period during full-node work: hang or lost launches? Node side.

  s06_repro.py --rocm R --out O --bin BUILD_DIR --runs N [--workloads "sweep lcount"] [modes...]

Workloads: sweep (single-process RCCL all-reduce on every visible GPU, 1-64 MiB, 4,000 calls per size; checks the
result on every GPU), lcount (no RCCL: one thread launches one-wave atomic-increment kernels round robin on every GPU
for 8 s; every GPU's counter must equal its launches), arp (rccl-tests all_reduce_perf from the ROCm install).
A run counts as hung when its log has not grown for 60 s (GPU activity and thread states saved, then its process group
is killed). Runs of all workloads and modes are shuffled. Each prints
``s06r workload=<w> mode=<m> run<r> rc= hung= elapsed= teardown_warning= <progress>`` (progress: lcount
``lost= launched= failed=`` from its DONE line, sweep ``sizes_done= result_ok=``, empty values when the program printed
no DONE line). When the build left s06_sweep out on purpose (no RCCL) the other workloads run alone and
``s06r not_run=sweep reason=[...]`` says why.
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

PERIODS = {
    "none": None,
    "kt": ["--kernel-trace"],
    "kt_cp": ["--kernel-trace", "--collection-period", "1:1:0", "2:1:15"],
    "kt_cp1": ["--kernel-trace", "--collection-period", "1:1:0"],
    "sys_cp": ["--sys-trace", "--collection-period", "1:1:0", "2:1:15"],
}


def descendants(pid: int) -> list[int]:
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        try:
            kids = [int(x) for x in Path(f"/proc/{p}/task/{p}/children").read_text().split()]
        except OSError:
            kids = []
        out += kids
        todo += kids
    return out


def comm(pid: int) -> str:
    return lc.read(f"/proc/{pid}/comm").strip()


def build_skips(build_dir: str) -> dict[str, str]:
    """{program: reason} of the programs the shared build left out on purpose (its skipped_programs.txt)."""
    out = {}
    for line in lc.read(Path(build_dir) / "skipped_programs.txt").splitlines():
        name, sep, why = line.partition(": ")
        if sep:
            out[name.strip()] = why.strip()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--hw")
    ap.add_argument("--bin", required=True)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--workloads", default="sweep lcount")
    ap.add_argument("modes", nargs="*")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = lc.base_env(a.rocm)
    env["NCCL_DEBUG"] = "WARN"
    ng = lc.visible_gpu_count()
    wls, modes = a.workloads.split(), a.modes or ["none", "kt", "kt_cp", "sys_cp"]
    apps = {
        "sweep": ([f"{a.bin}/s06_sweep", "4000", "1048576", "67108864"], "s06_sweep"),
        "lcount": ([f"{a.bin}/s06_lcount", "8", "100"], "s06_lcount"),
        "arp": (
            [
                f"{a.rocm}/bin/all_reduce_perf",
                "-b",
                "1M",
                "-e",
                "64M",
                "-f",
                "2",
                "-g",
                str(ng),
                "-n",
                "400",
                "-w",
                "5",
                "-c",
                "1",
            ],
            "all_reduce_perf",
        ),
    }
    skipped = build_skips(a.bin)
    for w in list(wls):
        if os.access(apps[w][0][0], os.X_OK):
            continue
        if w == "sweep" and apps[w][1] in skipped and len(wls) > 1:
            # optional program the build left out on purpose (no RCCL): the other workloads still run
            lc.log(f"s06r not_run=sweep reason=[{skipped[apps[w][1]]}]")
            wls.remove(w)
            continue
        lc.log(f"s06r {'missing=all_reduce_perf' if w == 'arp' else 'build_failed=' + w}")
        return 2
    lc.log(f"s06r gpus={ng} workloads={' '.join(wls)} modes={' '.join(modes)} runs={a.runs}")
    items = [(w, m, r) for r in range(1, a.runs + 1) for w in wls for m in modes]
    random.shuffle(items)
    v3 = f"{a.rocm}/bin/rocprofv3"
    for w, m, r in items:
        d = Path(tempfile.mkdtemp(prefix=f"s06r_{w}_{m}_{r}_", dir=lc.SHM))
        lf = out / f"{w}_{m}_r{r}.log"
        app, pn = apps[w]
        pre = [] if PERIODS[m] is None else [v3, *PERIODS[m], "-d", str(d), "-o", "run", "--"]
        start = time.time()
        f = open(lf, "w")  # noqa: SIM115 - closed below
        p = lc.procs.spawn_group([*pre, *app], env=env, stdout=f, stderr=subprocess.STDOUT)
        f.close()
        hung = 0
        while p.poll() is None:
            time.sleep(5)
            p2 = next((x for x in [p.pid, *descendants(p.pid)] if comm(x) == pn[:15]), None)
            if p2 is None:
                continue
            if time.time() - lf.stat().st_mtime > 60:
                hung = 1
                _rc, so, _ = lc.capture([f"{a.rocm}/bin/amd-smi", "metric", "-u"], env=env, timeout=60)
                (out / f"{w}_{m}_r{r}_hang_gpu.txt").write_text(
                    " ".join(x for x in so.splitlines() if "GFX_ACTIVITY" in x)
                )
                thr = []
                for t in Path(f"/proc/{p2}/task").glob("*"):
                    st = lc.read(t / "stat").rsplit(")", 1)[-1].split()
                    thr.append(f"{t.name} {lc.read(t / 'wchan')} {' '.join(st[i] for i in (0, 11, 12) if i < len(st))}")
                (out / f"{w}_{m}_r{r}_hang_threads.txt").write_text("\n".join(thr))
                lc.kill_group(p.pid)
                time.sleep(3)
                break
        rc = lc.shell_rc(p.wait())
        txt = lc.read(lf)
        if w == "arp":
            prog = f"sizes_done={lc.count_lines(txt, r'^ +[0-9]+ +[0-9]+ +float')}"
        elif w == "sweep":
            ok = re.findall(r"^DONE ok=([01])", txt, re.M)
            prog = f"sizes_done={lc.count_lines(txt, '^SIZE ')} result_ok={ok[-1] if ok else ''}"
        else:
            m2 = re.findall(
                r"^DONE launched=(\d+) lost=(\d+)(?: failed=(\d+))?(?: ok=[01])?(?: extra=(\d+) idle_gpus=(\d+))?",
                txt,
                re.M,
            )
            last = m2[-1] if m2 else ("",) * 5
            prog = f"lost={last[1]} launched={last[0]} failed={last[2]} extra={last[3]} idle_gpus={last[4]}"
        extra = lc.read(out / f"{w}_{m}_r{r}_hang_gpu.txt") if hung else ""
        lc.log(
            f"s06r workload={w} mode={m} run{r} rc={rc} hung={hung} elapsed={int(time.time() - start)}s "
            f"teardown_warning={txt.count('Completion monitor retired')} {prog} {extra}"
        )
        lc.rm(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

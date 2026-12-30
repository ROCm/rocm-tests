# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Device counting in the other order, and process churn next to a victim, node side.

  batch_e.py --rocm R --out O --gpu G [--gpu2 G2] --hw HW.json --bin BUILD_DIR --src AREA_SRC --runs N [phases...]

dcrev  the user's --pmc job starts first, then a root device-counter session (rocprof-sys-run, SQ_WAVES)
churn  a neighbour that starts and exits GPU processes on the victim's GPU, unprofiled or under --sys-trace, and
       (with a second GPU) unprofiled on another GPU; the victim is a --pmc run (doubled counts), a kernel-traced run
       (duration outliers) or, as the no-profiler control, self_time (each dispatch timed on the GPU). While the
       victim runs, the GPUs on which the neighbour's processes have queues are sampled from KFD sysfs.
"""

from __future__ import annotations

import argparse
import collections
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time

import labcommon as lc
import waits

# the churn victim (8,000 dispatches) runs a few seconds, also next to a churning neighbour: past this it hangs
VICTIM_LIMIT_S = 600

SYSENV = (
    "ROCPROFSYS_TRACE=0 ROCPROFSYS_PROFILE=0 ROCPROFSYS_USE_SAMPLING=0 ROCPROFSYS_USE_ROCPD=1 "
    "ROCPROFSYS_USE_PROCESS_SAMPLING=1 ROCPROFSYS_PROCESS_SAMPLING_FREQ=100 ROCPROFSYS_ROCM_DOMAINS=marker_api "
    "ROCPROFSYS_GPU_PERF_COUNTERS=SQ_WAVES"
)


def wavestat(f: Path | None, w: int) -> str:
    v = [
        float(r["Counter_Value"])
        for r in lc.csv_rows(f)
        if r.get("Counter_Name") == "SQ_WAVES" and "fixed_waves" in r["Kernel_Name"]
    ]
    c = collections.Counter(v)
    return f"n={len(v)} wrong={len(v) - c[w]} doubles={c[2 * w]} other={len(v) - c[w] - c[2 * w]}"


def durstat(f: Path | None) -> str:
    d = sorted(
        (int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e3
        for r in lc.csv_rows(f)
        if "fixed_waves" in r["Kernel_Name"]
    )
    if not d:
        return "n=0"
    med = d[len(d) // 2]
    return (
        f"n={len(d)} median_us={med:.1f} p99_us={d[int(0.99 * len(d))]:.1f} p999_us={d[int(0.999 * len(d))]:.1f} "
        f"max_us={d[-1]:.1f} over_2x={sum(1 for x in d if x > 2 * med)}"
    )


def selfstat(log_path: Path) -> str:
    """The self_time line in durstat's fields (dispatch times measured on the GPU, no profiler)."""
    txt = lc.read(log_path)
    m = re.search(
        r"^SELF dispatches=(\d+).* median_us=([0-9.]+) p99_us=([0-9.]+) max_us=([0-9.]+) " r"over_2x_median=(\d+).*$",
        txt,
        re.M,
    )
    if not m:
        last = (txt.strip().splitlines() or [""])[-1][:80].replace(" ", "_")
        return f"self_failed=[{last}]"
    return f"n={m.group(1)} median_us={m.group(2)} p99_us={m.group(3)} max_us={m.group(4)} over_2x={m.group(5)}"


def children(pid: int) -> list[int]:
    try:
        return [int(x) for x in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]
    except OSError:
        return []


def nbq(victim: subprocess.Popen, seen: set) -> None:
    """(pid, gpu_id) of every other KFD process queue, sampled every 0.1 s while the victim runs."""
    while victim.poll() is None:
        own = {victim.pid, *children(victim.pid)}
        for f in lc.KFD_PROC.glob("*/queues/*/gpuid"):
            p = int(f.parts[len(lc.KFD_PROC.parts)])
            if p in own:
                continue
            g = lc.read(f).strip()
            if g:
                seen.add((p, g))
        time.sleep(0.1)


def nbqstat(seen: set, vg: str) -> str:
    if lc.procs.in_child_pidns():
        return "attribution=unavailable(child_pid_namespace)"
    nv = len({p for p, g in seen if g == vg})
    no = len({p for p, g in seen if g != vg})
    return f"victim_gpu_id={vg} nb_pids_on_victim_gpu={nv} nb_pids_on_other_gpus={no} attribution=ok"


class Batch:
    def __init__(self, a):
        self.a = a
        self.hw = lc.Hw(a.hw)
        self.out = Path(a.out)
        self.env = lc.base_env(a.rocm)
        self.env.pop("ROCR_VISIBLE_DEVICES", None)
        self.v3 = f"{a.rocm}/bin/rocprofv3"
        self.b = f"{a.bin}/pmc_fixed"
        self.st = f"{a.bin}/self_time"
        self.waves = 304 * 256 // int(self.hw.get("wave_size", 64) or 64)

    def genv(self, g: str) -> dict:
        return dict(self.env, ROCR_VISIBLE_DEVICES=g)

    def spawn(self, argv: list[str], env: dict, log_path: Path) -> subprocess.Popen:
        lf = open(log_path, "w")  # noqa: SIM115 - closed below
        p = subprocess.Popen(argv, env=env, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        lf.close()
        return p

    def dcrev(self) -> None:
        g = self.a.gpu
        _rc, so, _ = lc.capture(
            [lc.sys_python(), f"{self.a.src}/perf_level_info.py", "info", g], env=self.env, timeout=120
        )
        lc.log(so.strip().splitlines()[-1] if so.strip() else "perf_level gpu=NA")
        for r in range(1, self.a.runs + 1):
            d = lc.fresh_dir(self.out / f"dcrev_r{r}")
            bar = f"{tempfile.gettempdir()}/dcrev_bar_{os.getpid()}"
            lc.rm(bar)
            lc.idle_check(f"dcrev_r{r}_before", g)
            pu = self.spawn(
                [
                    self.v3,
                    "--pmc",
                    "SQ_WAVES",
                    "GRBM_COUNT",
                    "--output-format",
                    "csv",
                    "-d",
                    str(d / "user"),
                    "-o",
                    "run",
                    "--",
                    self.b,
                    "b",
                    "40000",
                    "20000",
                ],
                self.genv(g),
                d / "user.log",
            )
            for _ in range(600):
                if re.search(r"fixed_waves|PPID", lc.read(d / "user.log")):
                    break
                time.sleep(0.1)
            time.sleep(8)
            pd = self.spawn(
                [
                    *lc.sudo_prefix(),
                    "env",
                    f"PATH={self.env['PATH']}",
                    f"LD_LIBRARY_PATH={self.env['LD_LIBRARY_PATH']}",
                    f"ROCR_VISIBLE_DEVICES={g}",
                    "HSA_DISABLE_COREDUMP_ON_EXCEPTION=1",
                    *SYSENV.split(),
                    f"ROCPROFSYS_OUTPUT_PATH={d}/sys",
                    f"{self.a.rocm}/bin/rocprof-sys-run",
                    "--",
                    self.b,
                    "a",
                    "0",
                    "1",
                    bar,
                    "10",
                ],
                self.env,
                d / "daemon.log",
            )
            for _ in range(600):
                if re.search(r"^READY", lc.read(d / "daemon.log"), re.M):
                    break
                time.sleep(0.1)
            Path(bar).touch()
            ru, hu = waits.wait_or_kill(pu, VICTIM_LIMIT_S)
            rd, hd = waits.wait_or_kill(pd, VICTIM_LIMIT_S)
            lc.rm(bar)
            lc.idle_check(f"dcrev_r{r}_after", g)
            if os.geteuid() != 0:
                lc.privileged.run_as_root(["chown", "-R", f"{os.getuid()}:{os.getgid()}", str(d)], timeout=120)
            f = lc.find_first(d / "user", "*counter_collection.csv")
            logs = lc.read(d / "user.log") + lc.read(d / "daemon.log")
            sec = re.search(r"seconds=[0-9.]*", lc.read(d / "user.log"))
            _rc, so, se = lc.capture(
                [lc.sys_python(), f"{self.a.src}/sum_device_counter.py", str(d / "sys"), "SQ_WAVES"],
                env=self.env,
                timeout=300,
            )
            tot = ((so + se).strip().splitlines() or [""])[-1]
            lc.log(
                f"dcrev run{r} user_rc={ru} daemon_rc={rd} user_hung={hu} daemon_hung={hd} "
                f"user_seconds={sec.group(0) if sec else ''} "
                f"user[{wavestat(f, self.waves)}] daemon[{tot}] "
                f"lock_warnings={lc.count_lines(logs, r'(?i)inaccurate|profiler attached|could not be locked')} "
                f"perf_level_warnings={logs.count('power_dpm_force_performance_level')}"
            )
            lc.log(f"dcrev run{r} daemon timeline: {timeline(d / 'sys')[:300]}")

    def churn_loop(self, mode: str, stop: Path, count: dict) -> None:
        g, g2 = self.a.gpu, self.a.gpu2
        shm = Path(tempfile.mkdtemp(prefix="churn_", dir=lc.SHM))
        while not stop.exists():
            if mode == "sys":
                lc.run(
                    [
                        self.v3,
                        "--sys-trace",
                        "--output-format",
                        "csv",
                        "-d",
                        str(shm),
                        "-o",
                        "run",
                        "--",
                        self.b,
                        "a",
                        "5",
                        "1000",
                    ],
                    env=self.genv(g),
                    timeout=600,
                )
            else:
                lc.run([self.b, "a", "5", "1000"], env=self.genv(g2 if mode == "other" else g), timeout=600)
            count["k"] += 1
        lc.rm(shm)

    def churn(self) -> None:
        g, g2 = self.a.gpu, self.a.gpu2
        nbs = ["none", "plain", "sys"] + (["other"] if g2 and g2 != g else [])
        vg = lc.gpu_id(g)
        for r in range(1, self.a.runs + 1):
            for nb in nbs:
                for v in ("pmc", "kt", "self"):
                    if v == "self" and not os.access(self.st, os.X_OK):
                        lc.log(f"churn neighbour={nb} victim=self run{r} skipped=no_self_time_binary")
                        continue
                    d = lc.fresh_dir(self.out / f"churn_{nb}_{v}_r{r}")
                    stop = Path(tempfile.gettempdir()) / f"churn_stop_{os.getpid()}"
                    lc.rm(stop)
                    lc.idle_check(f"churn_{nb}_{v}_r{r}_before")
                    count = {"k": 0}
                    th = None
                    if nb != "none":
                        th = threading.Thread(target=self.churn_loop, args=(nb, stop, count), daemon=True)
                        th.start()
                        time.sleep(3)
                    csv = ["--output-format", "csv", "-d", str(d), "-o", "run", "--"]
                    argv = {
                        "pmc": [self.v3, "--pmc", "SQ_WAVES", *csv, self.b, "a", "8000", "20000"],
                        "kt": [self.v3, "--kernel-trace", *csv, self.b, "a", "8000", "20000"],
                        "self": [self.st, "8000", "20000"],
                    }[v]
                    vp = self.spawn(argv, self.genv(g), d / "run.log")
                    seen: set = set()
                    qt = threading.Thread(target=nbq, args=(vp, seen), daemon=True)
                    qt.start()
                    rc, hung = waits.wait_or_kill(vp, VICTIM_LIMIT_S)
                    qt.join()
                    stop.touch()
                    if th is not None:
                        th.join()
                    lc.idle_check(f"churn_{nb}_{v}_r{r}_after")
                    if v == "pmc":
                        st = wavestat(lc.find_first(d, "*counter_collection.csv"), self.waves)
                    elif v == "kt":
                        st = durstat(lc.find_first(d, "*kernel_trace.csv"))
                    else:
                        st = selfstat(d / "run.log")
                    sec = re.search(r"seconds=[0-9.]*", lc.read(d / "run.log"))
                    lc.log(
                        f"churn neighbour={nb} victim={v} run{r} rc={rc} hung={hung} neighbour_processes={count['k']} "
                        f"{st} "
                        f"{sec.group(0) if sec else ''} {nbqstat(seen, vg)}"
                    )
                    lc.drop_big(d, 1 << 20, "*.csv")
                    lc.rm(stop)


def timeline(sysdir: Path) -> str:
    """Per-second SQ_WAVES of the device-counter session (rocpd)."""
    import sqlite3

    dbs = sorted(sysdir.rglob("rocpd-*.db")) if sysdir.is_dir() else []
    if not dbs:
        return "no_database"
    try:
        db = sqlite3.connect(dbs[-1])
        ids = {r[0] for r in db.execute("select id from rocpd_info_pmc where name like 'SQ_WAVES[%'")}
        q = (
            "select s.timestamp, e.pmc_id, e.value from rocpd_sample s join rocpd_pmc_event e on e.id = s.event_id "
            "and e.guid = s.guid"
        )
        rows = sorted((ts, v) for ts, pid, v in db.execute(q) if pid in ids)
    except sqlite3.Error as e:
        return f"db_error({e})"
    if not rows:
        return "no_samples"
    t0 = rows[0][0]
    per: dict = collections.defaultdict(float)
    nz: collections.Counter = collections.Counter()
    for ts, v in rows:
        per[int((ts - t0) / 1e9)] += v
        nz[int((ts - t0) / 1e9)] += v != 0
    return " ".join(f"{s}s:{per[s]:.0f}({nz[s]})" for s in sorted(per))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--gpu2", default="")
    ap.add_argument("--hw")
    ap.add_argument("--bin", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("phases", nargs="*")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    bt = Batch(a)
    if not os.access(bt.b, os.X_OK):
        lc.log(f"LAB_INFRA_ERROR missing_binary={bt.b}")
        return 1
    for ph in a.phases or ["dcrev", "churn"]:
        getattr(bt, ph)()
        lc.log(f"[{time.strftime('%H:%M:%S')}] case {ph} done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

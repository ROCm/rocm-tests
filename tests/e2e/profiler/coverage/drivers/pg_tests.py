# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Partitioned-GPU scenarios in the current partition mode (the test never changes it), node side.

  pg_tests.py --rocm R --out O --hw HW.json --bin BUILD_DIR [cases...]

pg06  enumeration and record attribution per partition (first, last of GPU 0, last of the node)
pg04  one process seeing 1, 8 and all partitions: start-up time and host memory, plain, kernel trace, PC sampling
pg05  one profiled process per partition, all at once: complete traces
pg02  counters on two partitions of one physical GPU at the same time
pg03  an aggressor on partition 0 (system trace, PC sampling); victims on its sibling partition and on another GPU
"""

from __future__ import annotations

import argparse
import collections
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

import labcommon as lc

PCS = "--pc-sampling-unit time --pc-sampling-method host_trap --pc-sampling-interval 1000"


def physical_gpus() -> int:
    locs = set()
    for n in lc.gpu_nodes():
        p = lc.props_of(n)
        locs.add((p.get("domain", 0), p.get("location_id", 0)))
    return len(locs)


def first_step_s(f: Path) -> str:
    m = re.search(r"^STEP.*\bt_s=(\S+)", lc.read(f), re.M)
    return m.group(1) if m else ""


class Pg:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.env = lc.base_env(a.rocm)
        self.env.pop("ROCR_VISIBLE_DEVICES", None)
        self.b, self.cm = f"{a.bin}/attach_target", f"{a.bin}/cumask_filter_bench"
        self.v3 = f"{a.rocm}/bin/rocprofv3"
        self.ng = len(lc.gpu_nodes())
        self.phys = physical_gpus() or 1
        self.per = max(1, self.ng // self.phys)
        self.shm = tempfile.mkdtemp(prefix="pg_", dir=lc.SHM)

    def genv(self, g, extra: dict | None = None) -> dict:
        return dict(self.env, ROCR_VISIBLE_DEVICES=str(g), **(extra or {}))

    def pg06(self) -> None:
        for g in (0, self.per - 1, self.ng - 1):  # first partition twice in SPX, as the scenario defines
            d = Path(self.shm) / f"pg06_{g}"
            lc.rm(d)
            lf = self.out / f"pg06_{g}.log"
            rc = lc.run(
                [
                    self.v3,
                    "--kernel-trace",
                    "--output-format",
                    "csv",
                    "-d",
                    str(d),
                    "-o",
                    "run",
                    "--",
                    self.b,
                    "2",
                    "50",
                ],
                env=self.genv(g),
                timeout=600,
                out=lf,
            )
            kr = lc.csv_rows(lc.find_first(d, "*kernel_trace.csv"))
            ar = lc.csv_rows(lc.find_first(d, "*agent_info.csv"))
            ags = sorted({x.get("Agent_Id", "?") for x in kr})
            gpus = len([x for x in ar if (x.get("Agent_Type") or "").upper().endswith("GPU")])
            launched = " ".join(x.split("launched=")[-1] for x in lc.read(lf).splitlines() if "DONE" in x)
            lc.log(
                f"pg06 visible={g} rc={rc} kernels={len(kr)} launched={launched} agent_ids={ags} "
                f"gpu_agents_in_trace={gpus}"
            )
            lc.drop_out(d)
        _rc, so, se = lc.capture([self.v3, "--list-avail"], env=self.genv(0), timeout=600)
        (self.out / "pg06_list_avail_p0.txt").write_text(so + se)
        n = lc.count_lines(so + se, r"^\s*[A-Z][A-Z0-9_]+")
        lc.log(f"pg06 counters listed on partition 0: {n} lines")

    def pg04(self) -> None:
        for vis in (1, 8, self.ng):
            v = ",".join(str(i) for i in range(vis))
            for m in ("bare", "kernel", "pcs"):
                d = Path(self.shm) / "pg04"
                lc.rm(d)
                lf = self.out / f"pg04_{vis}_{m}.log"
                csv = ["--output-format", "csv", "-d", str(d), "-o", "run", "--"]
                pre = {"bare": [], "kernel": [self.v3, "--kernel-trace", *csv], "pcs": [self.v3, *PCS.split(), *csv]}[m]
                extra = {"ROCPROFILER_PC_SAMPLING_BETA_ENABLED": "on"} if m == "pcs" else {}
                t0 = time.time()
                p = lc.spawn([*pre, self.b, "5", "100"], self.genv(v, extra), lf)
                _pid, status, ru = os.wait4(p.pid, 0)
                p.returncode = os.waitstatus_to_exitcode(status)
                txt = lc.read(lf)
                lc.log(
                    f"pg04 visible={vis} mode={m} first_step_s={first_step_s(lf)} wall={time.time() - t0:.2f} "
                    f"maxrss_mb={ru.ru_maxrss // 1024} done={lc.count_lines(txt, '^DONE')}"
                )
        lc.rm(Path(self.shm) / "pg04")

    def pg05(self) -> None:
        d = Path(self.shm) / "pg05"
        lc.rm(d)
        (self.out / "pg05").mkdir(parents=True, exist_ok=True)
        start = time.time()
        procs = []
        for g in range(self.ng):
            lf = open(self.out / "pg05" / f"p{g}.log", "w")  # noqa: SIM115 - closed below
            procs.append(
                lc.procs.spawn_group(
                    [
                        self.v3,
                        "--kernel-trace",
                        "--output-format",
                        "csv",
                        "-d",
                        str(d / str(g)),
                        "-o",
                        "run",
                        "--",
                        self.b,
                        "20",
                        "100",
                    ],
                    env=self.genv(g),
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                )
            )
            lf.close()
        for p in procs:
            try:
                p.wait(timeout=300)
            except subprocess.TimeoutExpired:
                lc.kill_group(p.pid)  # rocprofv3 and the program it started
                p.wait()
        ok, bad = 0, []
        for g in range(self.ng):
            n = len(lc.csv_rows(lc.find_first(d / str(g), "*kernel_trace.csv")))
            ln = [
                x.split("launched=")[-1] for x in lc.read(self.out / "pg05" / f"p{g}.log").splitlines() if "DONE" in x
            ]
            if ln and str(n) == ln[-1]:
                ok += 1
            else:
                bad.append(f"{g}:{n}/{ln[-1] if ln else 'none'}")
        lc.log(
            f"pg05 processes={self.ng} complete_traces={ok} wall={int(time.time() - start)}s "
            f"mismatches:{' ' + ' '.join(bad) if bad else ' none'}"
        )
        lc.drop_out(d)

    def pg02(self) -> None:
        for c2 in ("solo", "pair"):
            dirs = [Path(self.shm) / f"pg02_{g}" for g in (0, 1)]
            for x in dirs:
                lc.rm(x)
            gs = (0,) if c2 == "solo" else (0, 1)
            procs = []
            for g in gs:
                lf = self.out / (f"pg02_{c2}.log" if c2 == "solo" else f"pg02_pair_{g}.log")
                procs.append(
                    lc.spawn(
                        [
                            self.v3,
                            "--pmc",
                            "SQ_WAVES",
                            "--output-format",
                            "csv",
                            "-d",
                            str(dirs[g]),
                            "-o",
                            "run",
                            "--",
                            self.b,
                            "5",
                            "100",
                        ],
                        self.genv(g),
                        lf,
                    )
                )
            for p in procs:
                p.wait()
            for g in (0, 1):
                f = lc.find_first(dirs[g], "*counter_collection.csv")
                if not f:
                    continue
                r = [float(x["Counter_Value"]) for x in lc.csv_rows(f)]
                c = collections.Counter(r)
                lc.log(
                    f"pg02 {c2} partition={g} rows {len(r)} distinct {len(c)} min {min(r) if r else 'NA'} max "
                    f"{max(r) if r else 'NA'} top {c.most_common(2)}"
                )
            for x in dirs:
                lc.drop_out(x)

    def pg03(self) -> None:
        sib, oth = 1, (2 if self.per == 1 else self.per)

        def victim(g) -> str:
            _rc, so, _ = lc.capture([self.cm, "filter"], env=self.genv(g, {"LAUNCHES": "2000"}), timeout=600)
            m = re.search(r"total_ms=([0-9.]*)", so)
            return m.group(1) if m else ""

        lc.log(f"pg03 victims alone: sibling={victim(sib)} other_gpu={victim(oth)} (partitions {sib} and {oth})")
        for m in ("sys", "pcs"):
            d = Path(self.shm) / "pg03"
            lc.rm(d)
            csv = ["--output-format", "csv", "-d", str(d), "-o", "run", "--"]
            pre = [self.v3, "--sys-trace", *csv] if m == "sys" else [self.v3, *PCS.split(), *csv]
            extra = {"LAUNCHES": "400000"} | ({"ROCPROFILER_PC_SAMPLING_BETA_ENABLED": "on"} if m == "pcs" else {})
            a = lc.spawn(
                [*pre, self.cm, "filter"], self.genv(0, extra), self.out / f"pg03_agg_{m}.log", start_new_session=True
            )
            time.sleep(12)
            _rc, so, se = lc.capture(
                [*lc.sudo_prefix(), "perf", "stat", "-a", "-e", "r0125", "--", "sleep", "5"], env=self.env, timeout=60
            )
            bl = next((x.split()[0] for x in (so + se).splitlines() if "r0125" in x), "")
            lc.log(f"pg03 aggressor={m} buslocks_5s={bl} victim_sibling={victim(sib)} victim_other_gpu={victim(oth)}")
            lc.kill_group(a.pid)
            a.wait()
            time.sleep(2)
        lc.rm(Path(self.shm) / "pg03")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--hw")
    ap.add_argument("--bin", required=True)
    ap.add_argument("cases", nargs="*")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    pg = Pg(a)
    for b in (pg.b, pg.cm):
        if not os.access(b, os.X_OK):
            lc.log(f"LAB_INFRA_ERROR missing_binary={b}")
            return 1
    mode = (
        lc.read(sorted(Path("/sys/class/drm").glob("card*/device/current_compute_partition"))[0]).strip()
        if sorted(Path("/sys/class/drm").glob("card*/device/current_compute_partition"))
        else "SPX"
    )
    lc.log(f"pg mode={mode or 'SPX'} gpu_agents={pg.ng} ")
    lc.log(f"pg layout physical_gpus={pg.phys} partitions_per_gpu={pg.per}")
    for c in a.cases or ["pg06", "pg04", "pg05", "pg02", "pg03"]:
        getattr(pg, c)()
        lc.log(f"[{time.strftime('%H:%M:%S')}] case {c} done")
    lc.rm(pg.shm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

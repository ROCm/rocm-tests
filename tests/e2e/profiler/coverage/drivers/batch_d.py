# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Counter trust and host cost, node side.

  batch_d.py --rocm R --out O --gpu G [--gpu2 G2] --hw HW.json --bin BUILD_DIR --src AREA_SRC --runs N [phases...]

dc        a root device-counter session (rocprof-sys-run with ROCPROFSYS_GPU_PERF_COUNTERS=SQ_WAVES around an idle
          pmc_fixed, as a site counter daemon runs) next to an unprofiled user and next to a user's --pmc
          (``dc <plain|pmc> run<r> daemon_rc= user_rc= daemon[<total line>] expected_user_waves= user[...]``)
tcc       the user's L2 request counters alone, next to an unprofiled memory-heavy neighbour on the same GPU and on
          another GPU (``tcc <solo|nb_same|nb_other> run<r> rc= | <SQ_WAVES> | <L2 requests> | <L2 reads>``)
dur       kernel durations of a compute, an L2-resident and a DRAM-sized kernel under kernel trace, kernel + HIP
          trace and two counter sets (``dur kernel=<k> mode=<m> run<r> rc= n= median_us= ...``)
l2legacy  L2 hit rate of an L2-sized kernel without a profiler, under kernel trace and under kernel + HIP trace,
          counted by a root device-counter session (``l2legacy mode=<m> run<r> ... hit_rate=<%>``; needs root or
          passwordless sudo, else ``l2legacy skipped=no_sudo``)
"""

from __future__ import annotations

import argparse
import collections
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time

import labcommon as lc

SYSENV = (
    "ROCPROFSYS_TRACE=0 ROCPROFSYS_PROFILE=0 ROCPROFSYS_USE_SAMPLING=0 ROCPROFSYS_USE_ROCPD=1 "
    "ROCPROFSYS_USE_PROCESS_SAMPLING=1 ROCPROFSYS_PROCESS_SAMPLING_FREQ=100 ROCPROFSYS_ROCM_DOMAINS=marker_api"
)
LOCK_WARN = re.compile(r"inaccurate|profiler attached|could not be locked", re.I)
# rocprofiler-sdk's warning when KFD refuses its device lock for lack of CAP_PERFMON (counters/ioctl.cpp)
PERM_WARN = re.compile(r"could not be locked for profiling due to lack of permissions")
CAP_SYS_ADMIN, CAP_PERFMON = 21, 38


def csvsum(f: Path | None, cn: str, ks: str, exp: float) -> str:
    v = [float(r["Counter_Value"]) for r in lc.csv_rows(f) if r.get("Counter_Name") == cn and ks in r["Kernel_Name"]]
    if not v:
        return f"{cn}: no_rows"
    c = collections.Counter(v)
    ex = f" exact={c[exp]} ({100 * c[exp] / len(v):.1f}%)" if exp >= 0 else ""
    return f"{cn}: n={len(v)}{ex} min={min(v):.0f} median={statistics.median(v):.0f} max={max(v):.0f} distinct={len(c)}"


def durs(f: Path | None, kind: str, ks: str) -> str:
    rows = lc.csv_rows(f)
    if kind == "pmc":
        seen = {}
        for r in rows:
            if ks in r["Kernel_Name"]:
                seen[r["Dispatch_Id"]] = int(r["End_Timestamp"]) - int(r["Start_Timestamp"])
        d = list(seen.values())
    else:
        d = [int(r["End_Timestamp"]) - int(r["Start_Timestamp"]) for r in rows if ks in r["Kernel_Name"]]
    d = d[50:]  # skip warm-up
    if not d:
        return "n=0"
    s = sorted(d)
    return (
        f"n={len(d)} median_us={statistics.median(d) / 1e3:.2f} p10_us={s[len(s) // 10] / 1e3:.2f} "
        f"p90_us={s[9 * len(s) // 10] / 1e3:.2f}"
    )


def ready(*logs: Path, limit: float = 90.0) -> None:
    end = time.time() + limit
    while time.time() < end:
        if all(re.search(r"^READY", lc.read(f), re.M) for f in logs):
            return
        time.sleep(0.1)


class Batch:
    def __init__(self, a):
        self.a = a
        self.hw = lc.Hw(a.hw)
        self.out = Path(a.out)
        self.env = lc.base_env(a.rocm)
        self.env.pop("ROCR_VISIBLE_DEVICES", None)
        self.b = f"{a.bin}/pmc_fixed"
        self.v3 = f"{a.rocm}/bin/rocprofv3"
        self.waves = 304 * 256 // int(self.hw.get("wave_size", 64) or 64)
        self.avail = ""

    def genv(self, g: str) -> dict:
        return dict(self.env, ROCR_VISIBLE_DEVICES=g)

    def cnt(self, name: str) -> str:
        """The counter, its family equivalent, or the name itself when rocprofv3 --list-avail lists it (derived
        counters are not in the hardware profile's list); '' when absent."""
        c = self.hw.counter(name)
        if not c and re.search(rf"(^|[^A-Za-z0-9_]){re.escape(name)}([^A-Za-z0-9_]|$)", self.avail, re.M):
            c = name
        return c

    def daemon(self, d: Path, g: str, counters: str, bar: str, hold: int) -> subprocess.Popen:
        argv = [
            *lc.sudo_prefix(),
            "env",
            f"PATH={self.env['PATH']}",
            f"LD_LIBRARY_PATH={self.env['LD_LIBRARY_PATH']}",
            f"ROCR_VISIBLE_DEVICES={g}",
            "HSA_DISABLE_COREDUMP_ON_EXCEPTION=1",
            *SYSENV.split(),
            f"ROCPROFSYS_GPU_PERF_COUNTERS={counters}",
            f"ROCPROFSYS_OUTPUT_PATH={d}/sys",
            f"{self.a.rocm}/bin/rocprof-sys-run",
            "--",
            self.b,
            "a",
            "0",
            "1",
            bar,
            str(hold),
        ]
        lf = open(d / "daemon.log", "w")  # noqa: SIM115 - closed below
        p = subprocess.Popen(argv, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        lf.close()
        return p

    def chown(self, d: Path) -> None:
        if os.geteuid() != 0:
            lc.privileged.run_as_root(["chown", "-R", f"{os.getuid()}:{os.getgid()}", str(d)], timeout=120)

    def device_total(self, d: Path, counter: str) -> str:
        _rc, so, se = lc.capture(
            [lc.sys_python(), f"{self.a.src}/sum_device_counter.py", str(d / "sys"), counter], env=self.env, timeout=300
        )
        lines = (so + se).strip().splitlines()
        return lines[-1] if lines else ""

    def perf_level(self, g: str) -> None:
        """Device counting on RDNA without KFD profiler interface v2 needs GPU perf level profile_standard (documented):
        the level is recorded (never changed here) and, where the precondition applies, rocprofv3 --doctor's lines."""
        py, src = lc.sys_python(), self.a.src
        _rc, so, _ = lc.capture([py, f"{src}/perf_level_info.py", "info", g], env=self.env, timeout=120)
        line = so.strip().splitlines()[-1] if so.strip() else ""
        lc.log(line)
        if "perf_level_needed=1" in line:
            _rc, so, _ = lc.capture([py, f"{src}/perf_level_info.py", "doctor"], env=self.env, timeout=300)
            lc.log(so.strip().splitlines()[-1] if so.strip() else "doctor rc=NA")

    def pl_warning(self, logs: list[Path]) -> None:
        """The SDK's perf-level warning (counter collection at a level other than profile_standard): the first one."""
        for f in logs:
            m = re.search(r"^.*power_dpm_force_performance_level.*$", lc.read(f), re.M)
            if m:
                text = re.sub(r"^.*controller\.cpp:[0-9]*\] *", "", m.group(0)).replace("[", "").replace("]", "")
                lc.log(f"perf_level_warning src={f.stem} text=[{text[:300]}]")
                return
        lc.log("perf_level_warning src=none text=[]")

    def session_caps(self) -> None:
        """Effective capabilities of a process started as the daemon is (root, else sudo -n): KFD locks a device for
        counting other processes' waves only with CAP_PERFMON or CAP_SYS_ADMIN."""
        rc, so, _ = lc.capture([*lc.sudo_prefix(), "cat", "/proc/self/status"], env=self.env, timeout=120)
        m = re.search(r"^CapEff:\s*([0-9a-fA-F]+)", so, re.M)
        if rc or not m:
            lc.log("session_caps unknown")
            return
        v = int(m.group(1), 16)
        lc.log(f"session_caps perfmon={v >> CAP_PERFMON & 1} sys_admin={v >> CAP_SYS_ADMIN & 1}")

    def perm_warning(self, logs: list[Path]) -> None:
        """The SDK's first device-lock permission warning in the daemon consoles (file:line and text)."""
        for f in logs:
            for i, line in enumerate(lc.read(f).splitlines(), 1):
                if PERM_WARN.search(line):
                    text = line.replace("[", "").replace("]", "")[:300]
                    lc.log(f"perm_warning src={f.parent.name}/{f.name}:{i} text=[{text}]")
                    return

    def dc(self) -> None:
        g, n = self.a.gpu, self.a.runs
        self.perf_level(g)
        self.session_caps()
        logs = []
        for r in range(1, n + 1):
            for m in ("plain", "pmc"):
                d = lc.fresh_dir(self.out / f"dc_{m}_r{r}")
                bar = f"{tempfile.gettempdir()}/dc_bar_{os.getpid()}"
                lc.rm(bar)
                lc.idle_check(f"dc_{m}_r{r}_before", g)
                pd = self.daemon(d, g, "SQ_WAVES", bar, 60)
                ready(d / "daemon.log")
                Path(bar).touch()
                time.sleep(3)
                app = [self.b, "b", "4000", "20000"]
                if m == "pmc":
                    app = [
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
                        *app,
                    ]
                ru = lc.run(app, env=self.genv(g), timeout=1800, out=d / "user.log")
                rd = lc.shell_rc(pd.wait())
                lc.idle_check(f"dc_{m}_r{r}_after", g)
                self.chown(d)
                tot = self.device_total(d, "SQ_WAVES")
                f = lc.find_first(d / "user", "*counter_collection.csv")
                user = csvsum(f, "SQ_WAVES", "fixed_waves<1>", self.waves) if f else "n/a"
                dl, ul = lc.read(d / "daemon.log"), lc.read(d / "user.log")
                lc.log(
                    f"dc {m} run{r} daemon_rc={rd} user_rc={ru} daemon[{tot}] expected_user_waves={4000 * self.waves} "
                    f"user[{user}] lock_warnings_daemon={lc.count_lines(dl, LOCK_WARN.pattern)} "
                    f"lock_warnings_user={lc.count_lines(ul, LOCK_WARN.pattern)} "
                    f"perf_level_warnings_daemon={dl.count('power_dpm_force_performance_level')} "
                    f"perf_level_warnings_user={ul.count('power_dpm_force_performance_level')}"
                )
                logs += [d / "daemon.log", d / "user.log"]
                lc.rm(bar)
        self.pl_warning(sorted(logs, key=lambda p: (p.name != "daemon.log", str(p))))
        self.perm_warning([f for f in logs if f.name == "daemon.log"])

    def tcc(self) -> None:
        g, g2, n = self.a.gpu, self.a.gpu2 or self.a.gpu, self.a.runs
        l2req, l2rd = self.cnt("TCC_REQ_sum"), self.cnt("TCC_EA0_RDREQ_sum")
        if not l2req:
            lc.log("tcc unsupported_counters=TCC_REQ_sum")
        cnt = " ".join(x for x in ("SQ_WAVES", l2req, l2rd) if x)
        for r in range(1, n + 1):
            for m in ("solo", "nb_same", "nb_other"):
                if m == "nb_other" and g2 == g:
                    lc.log("tcc nb_other skipped=second_gpu_is_the_gpu_under_test")
                    continue
                d = lc.fresh_dir(self.out / f"tcc_{m}_r{r}")
                bar = f"{tempfile.gettempdir()}/tcc_bar_{os.getpid()}"
                lc.rm(bar)
                lu = open(d / "user.log", "w")  # noqa: SIM115 - closed below
                pu = subprocess.Popen(
                    [
                        self.v3,
                        "--pmc",
                        *cnt.split(),
                        "--output-format",
                        "csv",
                        "-d",
                        str(d / "user"),
                        "-o",
                        "run",
                        "--",
                        self.b,
                        "a",
                        "3000",
                        "20000",
                        bar,
                    ],
                    env=self.genv(g),
                    stdout=lu,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                )
                lu.close()
                pn = None
                if m != "solo":
                    ln = open(d / "nb.log", "w")  # noqa: SIM115 - closed below
                    pn = subprocess.Popen(
                        [self.b, "m", "20000", "1024", bar],
                        env=self.genv(g if m == "nb_same" else g2),
                        stdout=ln,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                    )
                    ln.close()
                    ready(d / "user.log", d / "nb.log")
                else:
                    ready(d / "user.log")
                Path(bar).touch()
                ru = lc.shell_rc(pu.wait())
                if pn is not None:
                    pn.kill()
                    pn.wait()
                lc.rm(bar)
                f = lc.find_first(d / "user", "*counter_collection.csv")
                parts = [
                    csvsum(f, "SQ_WAVES", "fixed_waves<0>", self.waves),
                    csvsum(f, l2req, "fixed_waves<0>", -1),
                    csvsum(f, l2rd, "fixed_waves<0>", -1) if l2rd else "",
                ]
                lc.log(f"tcc {m} run{r} rc={ru} | " + " | ".join(parts))

    def dur(self) -> None:
        g, n = self.a.gpu, self.a.runs
        hit, miss = self.cnt("TCC_HIT_sum"), self.cnt("TCC_MISS_sum")
        for r in range(1, n + 1):
            for mode, arg, ks in (
                ("a", "20000", "fixed_waves"),
                ("l", "16", "stream_read<1>"),
                ("m", "1024", "stream_read<0>"),
            ):
                for p in ("kt", "sys", "pmc_grbm", "pmc_tcc"):
                    d = lc.fresh_dir(self.out / f"dur_{mode}_{p}_r{r}")
                    opts = {
                        "kt": ["--kernel-trace"],
                        "sys": ["--kernel-trace", "--hip-runtime-trace"],
                        "pmc_grbm": ["--pmc", "GRBM_COUNT"],
                        "pmc_tcc": ["--pmc", hit, miss],
                    }[p]
                    rc = lc.run(
                        [
                            self.v3,
                            *[x for x in opts if x],
                            "--output-format",
                            "csv",
                            "-d",
                            str(d),
                            "-o",
                            "run",
                            "--",
                            self.b,
                            mode,
                            "1000",
                            arg,
                        ],
                        env=self.genv(g),
                        timeout=1800,
                        out=d / "run.log",
                    )
                    kind = "pmc" if p.startswith("pmc") else "kt"
                    f = lc.find_first(d, "*counter_collection.csv" if kind == "pmc" else "*kernel_trace.csv")
                    extra = ""
                    if p == "pmc_tcc":
                        extra = f"| {csvsum(f, hit, ks, -1)} | {csvsum(f, miss, ks, -1)}"
                    lc.log(f"dur kernel={mode}({arg}) mode={p} run{r} rc={rc} {durs(f, kind, ks)} {extra}")
                    if not lc.keep_outputs():
                        for x in d.rglob("*.csv"):
                            lc.rm(x)

    def l2legacy(self) -> None:
        g, n = self.a.gpu, self.a.runs
        if not lc.sudo_ok():
            lc.log("l2legacy skipped=no_sudo")
            return
        hit, miss = self.cnt("TCC_HIT"), self.cnt("TCC_MISS")
        out = self.out / "l2"
        self.session_caps()
        logs = []
        for r in range(1, n + 1):
            for m in ("plain", "kt", "kt_legacy"):
                d = lc.fresh_dir(out / f"{m}_r{r}")
                bar = f"{tempfile.gettempdir()}/l2l_bar_{os.getpid()}"
                lc.rm(bar)
                pd = self.daemon(d, g, f"{hit},{miss}", bar, 20)
                ready(d / "daemon.log", limit=60)
                Path(bar).touch()
                time.sleep(2)
                pre = {
                    "plain": [],
                    "kt": [self.v3, "--kernel-trace"],
                    "kt_legacy": [self.v3, "--kernel-trace", "--hip-runtime-trace"],
                }[m]
                if pre:
                    pre += ["--output-format", "csv", "-d", str(d / "user"), "-o", "run", "--"]
                ru = lc.run([*pre, self.b, "l", "50000", "16"], env=self.genv(g), timeout=1800, out=d / "user.log")
                rd = lc.shell_rc(pd.wait())
                lc.rm(bar)
                self.chown(d)
                h = self.device_total(d, hit).rsplit("total=", 1)[-1]
                ms = self.device_total(d, miss).rsplit("total=", 1)[-1]
                try:
                    rate = f"{round(100 * int(h) / max(int(h) + int(ms), 1), 2)}%"
                except ValueError:
                    rate = "NA"
                sec = re.search(r"seconds=[0-9.]*", lc.read(d / "user.log"))
                lc.log(
                    f"l2legacy mode={m} run{r} user_rc={ru} daemon_rc={rd} TCC_HIT={h} TCC_MISS={ms} "
                    f"hit_rate={rate} expected_line_reads={50000 * 131072} {sec.group(0) if sec else ''}"
                )
                logs.append(d / "daemon.log")
                if not lc.keep_outputs():
                    for x in d.rglob("*.csv"):
                        lc.rm(x)
        self.perm_warning(logs)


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
    _rc, so, se = lc.capture([bt.v3, "--list-avail"], env=bt.genv(a.gpu), timeout=600)
    bt.avail = so + se
    (Path(a.out) / f"list_avail_g{a.gpu}.txt").write_text(bt.avail)
    found = sorted(set(re.findall(r"\bTCC_(?:REQ|HIT|MISS|EA0_RDREQ)_sum\b", bt.avail)))
    lc.log(f"TCC counters available: {' '.join(found)}")
    for ph in a.phases or ["dc", "tcc", "dur"]:
        getattr(bt, ph)()
        lc.log(f"case {ph} done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

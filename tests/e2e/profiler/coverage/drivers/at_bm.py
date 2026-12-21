# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Live attach and detach, node side. The attach runs as root (ptrace_scope=1 allows only that).

  at_bm.py --rocm R --out O --gpu G --hw HW.json --bin BUILD_DIR [cases...]

at01  cost of being attach-ready (ROCP_TOOL_ATTACH=1), and a HIP CU mask on an attach-ready process
at02  one capture with kernel trace, one with system trace (target and attach as root), and once root attaching to a
      normal user's target (cross_user); every target starts in its own new working directory
at03  20 attach/detach cycles on one process: its resident memory per cycle
at04  attach to a process tree: rocprofv3 to the parent, rocprof-sys-attach to the parent and to one child
at07  attach without permission (the attach as the node user)
at08  counters by attach: rocprofv3 --attach --pmc, rocprof-compute --attach-pid to a user's and to a root target
at09  the target gets SIGTERM during a capture: records written

at04 and at08 print every target's exit status (``target_rc=``); a target still running TARGET_LIMIT_S after the
attach is killed with its process tree and printed as ``target_hung=1``.
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import time

import labcommon as lc
import waits

# an attach target runs at most 40 s; when the driver waits for it, the attach is over: past this it hangs
TARGET_LIMIT_S = 180


def child_exits(log_text: str) -> list[str]:
    """'<pid>:<exit>/<signal>' of every worker the target's parent reaped (its 'PARENT child= exit= signal=' lines)."""
    return [f"{p}:{e}/{s}" for p, e, s in re.findall(r"^PARENT child=(\d+) exit=(-?\d+) signal=(\d+)", log_text, re.M)]


def med(f: Path, a: float, b: float) -> str:
    v = [
        float(m.group(2))
        for m in (re.search(r"t_s=([\d.]+) ms=([\d.]+)", x) for x in lc.read(f).splitlines())
        if m and a <= float(m.group(1)) < b
    ]
    return f"{statistics.median(v):.3f}" if v else "na"


def launched_between(f: Path, a: float, b: float) -> int:
    pts = [
        (float(m.group(1)), int(m.group(2)))
        for m in (re.search(r"t_s=([\d.]+) .*launched=(\d+)", x) for x in lc.read(f).splitlines())
        if m
    ]
    lo = max([n for t, n in pts if t <= a] or [0])
    hi = max([n for t, n in pts if t <= b] or [0])
    return hi - lo


def newest_pid(prefix: str) -> int | None:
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


def children(pid: int) -> list[int]:
    try:
        return [int(x) for x in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]
    except OSError:
        return []


def mask_cus(cus: int, nx: int) -> int:
    """CUs of the masked stream: at most half the GPU, a CU on every XCC, an even count (WGP pairs); 16 when the CU
    count is unknown (the same rule as the CU-mask queue-path case)."""
    if cus <= 0:
        return 16
    m = 16 if cus >= 64 else (cus // 8 // 2 * 2 if cus // 8 > 2 else 2)
    return (m + nx - 1) // nx * nx


RC_CONFIG_GLOB = "/tmp/rocprof_compute_sdk_config_*"


def rc_config_dirs() -> set[str]:
    """rocprof-compute's temporary SDK configuration files and directories in /tmp."""
    return set(glob.glob(RC_CONFIG_GLOB))


def new_rc_config_dirs(before: set[str], after: set[str]) -> list[str]:
    """The ones that appeared during at08 (the only ones it may delete: others belong to other sessions or users)."""
    return sorted(after - before)


class At:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.env = lc.base_env(a.rocm, a.gpu)
        self.env["PYTHONPATH"] = f"{a.rocm}/share/amd_smi"
        self.b = f"{a.bin}/attach_target"
        self.cm = f"{a.bin}/cumask_filter_bench"
        self.v3 = f"{a.rocm}/bin/rocprofv3"
        e = self.env
        self.su = [
            *lc.sudo_prefix(),
            "env",
            f"PATH={e['PATH']}",
            f"LD_LIBRARY_PATH={e['LD_LIBRARY_PATH']}",
            f"ROCM_PATH={a.rocm}",
            f"PYTHONPATH={e['PYTHONPATH']}",
            "HSA_DISABLE_COREDUMP_ON_EXCEPTION=1",
        ]
        self.rp = [*self.su, self.v3]

    def start_target(self, log_path: Path, secs, kps, kids, ready: bool, cwd: Path | None = None) -> subprocess.Popen:
        env = dict(self.env, ROCP_TOOL_ATTACH="1") if ready else self.env
        env = lc.at(env, cwd)
        lf = open(log_path, "w")  # noqa: SIM115 - closed below
        p = subprocess.Popen(
            [self.b, str(secs), str(kps), str(kids)],
            env=env,
            cwd=cwd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        lf.close()
        time.sleep(2)
        return p

    def start_root_target(self, log_path: Path, secs, kps, kids, cwd: Path | None = None):
        """Attach-ready target started as root: (sudo process, target pid)."""
        lf = open(log_path, "w")  # noqa: SIM115 - closed below
        w = subprocess.Popen(
            [
                *self.su,
                "ROCP_TOOL_ATTACH=1",
                f"ROCR_VISIBLE_DEVICES={self.a.gpu}",
                self.b,
                str(secs),
                str(kps),
                str(kids),
            ],
            cwd=cwd,
            stdout=lf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        lf.close()
        time.sleep(2)
        return w, newest_pid(f"{self.b} {secs} {kps} {kids}")

    def sudo_rows(self, d: Path, pattern: str) -> list[int]:
        script = f"find {d} -name '{pattern}' 2>/dev/null | while read f; do tail -n +2 \"$f\" | wc -l; done"
        _rc, so, _ = lc.capture([*lc.sudo_prefix(), "sh", "-c", script], env=self.env, timeout=300)
        return [int(x) for x in so.split() if x.isdigit()]

    def sudo_rm(self, *paths: Path) -> None:
        lc.run([*lc.sudo_prefix(), "rm", "-rf", *map(str, paths)], env=self.env, timeout=300)

    def at01(self) -> None:
        for r in range(1, 6):
            for ready in (0, 1):
                f = self.out / f"at01_ready{ready}_run{r}.log"
                self.start_target(f, 12, 200, 0, bool(ready)).wait()
                lc.log(f"at01 ready={ready} run{r} median_ms={med(f, 3, 12)}")
        hw = lc.Hw(self.a.hw)
        mc = mask_cus(int(hw.get("cu_count") or 0), int(hw.get("num_xcc") or 1))
        lc.log(f"at01 mask cu_count={hw.get('cu_count')} num_xcc={hw.get('num_xcc')} mask_cus={mc}")
        for tag, env in (("attach-ready", dict(self.env, ROCP_TOOL_ATTACH="1")), ("plain", self.env)):
            _rc, so, _ = lc.capture([self.cm, "cumask"], env=dict(env, MASK_CUS=str(mc)), timeout=600)
            lc.log(f"at01 cumask {tag}: {' '.join(so.splitlines())}")

    def at02(self) -> None:
        for mode in ("--kernel-trace", "--sys-trace", "cross_user"):
            tag = mode.replace("-", "").replace(" ", "")
            towner, opt = ("user", "--kernel-trace") if mode == "cross_user" else ("root", mode)
            f, d, c = self.out / f"at02_{tag}.log", self.out / f"at02_{tag}", self.out / f"at02_{tag}_cwd"
            self.sudo_rm(d, c)
            c.mkdir(parents=True)
            if towner == "root":
                w, tpid = self.start_root_target(f, 50, 200, 0, cwd=c)
            else:
                w = self.start_target(f, 50, 200, 0, True, cwd=c)
                tpid = w.pid
            time.sleep(10)
            rc = 1
            if tpid:
                rc = lc.run(
                    [
                        *self.rp,
                        "--attach",
                        str(tpid),
                        "--attach-duration-msec",
                        "15000",
                        opt,
                        "--output-format",
                        "csv",
                        "-d",
                        str(d),
                        "-o",
                        "run",
                    ],
                    env=self.env,
                    timeout=120,
                    out=self.out / f"at02_{tag}_rocprofv3.log",
                )
            trc = lc.shell_rc(w.wait())
            n = sum(self.sudo_rows(d, "*kernel_trace.csv"))
            txt = lc.read(f)
            _rc, own, _ = lc.capture(
                [*lc.sudo_prefix(), "stat", "-c", "%U", str(c / ".rocprofv3")], env=self.env, timeout=60
            )
            lc.log(
                f"at02 {tag} attacher=root target_owner={towner} target_found={1 if tpid else 0} rocprofv3_rc={rc} "
                f"target_rc={trc} before={med(f, 3, 12)} during={med(f, 14, 26)} after={med(f, 32, 50)} "
                f"kernels_traced={n} launched_12_27s={launched_between(f, 12, 27)} "
                f"pkl_errors={lc.count_lines(txt, r'(?i)pkl|Permission denied')} "
                f"mmap_errors={txt.count('mmap failed')} cwd_dot_owner={own.strip() or 'none'}"
            )
            log2 = lc.read(self.out / f"at02_{tag}_rocprofv3.log")
            for x in [x for x in log2.splitlines() if re.search(r"(?i)error|fail|attach", x)][:3]:
                lc.log(x[:200])

    def at03(self) -> None:
        f, d = self.out / "at03.log", self.out / "at03"
        self.sudo_rm(d)
        t = self.start_target(f, 400, 200, 0, True)
        time.sleep(5)
        for i in range(1, 21):
            rss0, s0 = rss(t.pid), lc.read(f).count("STEP")
            rc = lc.run(
                [
                    *self.rp,
                    "--attach",
                    str(t.pid),
                    "--attach-duration-msec",
                    "5000",
                    "--kernel-trace",
                    "--output-format",
                    "csv",
                    "-d",
                    str(d / f"c{i}"),
                    "-o",
                    "run",
                ],
                env=self.env,
                timeout=90,
                out=self.out / f"at03_c{i}.log",
            )
            time.sleep(5)
            rss1, s1 = rss(t.pid), lc.read(f).count("STEP")
            n = sum(self.sudo_rows(d / f"c{i}", "*kernel_trace.csv"))
            lc.log(f"at03 cycle={i} rc={rc} rss_kb={rss0}->{rss1} steps_during={s1 - s0} kernels={n}")
            if t.poll() is not None:
                lc.log("at03 target died")
                break
        if t.poll() is None:
            t.terminate()
        t.wait()
        if not lc.keep_outputs():
            self.sudo_rm(d)

    def at04(self) -> None:
        f, d = self.out / "at04.log", self.out / "at04"
        self.sudo_rm(d)
        t = self.start_target(f, 40, 200, 2, True)
        time.sleep(8)
        rc = lc.run(
            [
                *self.rp,
                "--attach",
                str(t.pid),
                "--attach-duration-msec",
                "10000",
                "--kernel-trace",
                "--output-format",
                "csv",
                "-d",
                f"{d}/%pid%",
                "-o",
                "run",
            ],
            env=self.env,
            timeout=120,
            out=self.out / "at04_rocprofv3.log",
        )
        trc, th = waits.wait_or_kill(t, TARGET_LIMIT_S)
        per = self.sudo_rows(d, "*kernel_trace.csv")
        rl = lc.read(self.out / "at04_rocprofv3.log")
        lc.log(
            f"at04 rc={rc} children={lc.read(f).count('PARENT')} trace_dirs={len(per)} "
            f"per_file={' '.join(map(str, per))} parent_refused={rl.count('thread not found')} target_rc={trc} "
            f"target_hung={th} child_exits=[{' '.join(child_exits(lc.read(f)))}]"
        )
        for x in [x for x in rl.splitlines() if re.search(r"(?i)error|child|attach", x)][:3]:
            lc.log(x[:200])
        # rocprof-sys-attach takes one process: attach to the parent, then to one child
        t = self.start_target(Path(f"{f}.sys"), 40, 200, 2, True)
        time.sleep(8)
        kids = children(t.pid)
        for who in ("parent", "child"):
            p = t.pid if who == "parent" else (kids[0] if kids else t.pid)
            sd = d / f"sys_{who}"
            self.sudo_rm(sd)
            src = lc.run(
                [
                    *self.su,
                    "ROCPROFSYS_USE_ROCPD=1",
                    f"{self.a.rocm}/bin/rocprof-sys-attach",
                    "-p",
                    str(p),
                    "-d",
                    "8",
                    "-F",
                    "rocpd",
                    "-o",
                    str(sd),
                ],
                env=self.env,
                timeout=120,
                out=self.out / f"at04_sys_{who}.log",
            )
            script = (
                "import glob,sqlite3,sys\nn=0\nfor db in glob.glob(sys.argv[1]+'/**/*.db',recursive=True):\n"
                "    try: n+=sqlite3.connect(db).execute('select count(*) from kernels').fetchone()[0]\n"
                "    except Exception: pass\nprint(n)"
            )
            _rc, so, _ = lc.capture(
                [*lc.sudo_prefix(), lc.sys_python(), "-c", script, str(sd)], env=self.env, timeout=300
            )
            k = int(so.strip()) if so.strip().isdigit() else 0
            refused = lc.read(self.out / f"at04_sys_{who}.log").count("thread not found")
            lc.log(f"at04 sys_{who} rc={src} kernels={k} children={len(kids)} refused={refused}")
        src_t, sh = waits.wait_or_kill(t, TARGET_LIMIT_S)
        lc.log(f"at04 sys_target_rc={src_t} sys_target_hung={sh}")

    def at07(self) -> None:
        f = self.out / "at07.log"
        t = self.start_target(f, 20, 200, 0, True)
        time.sleep(3)
        d = Path(f"/tmp/at07_{os.getpid()}")  # nosec B108 - removed below
        al = self.out / "at07_rocprofv3.log"
        rc = lc.run(
            [
                self.v3,
                "--attach",
                str(t.pid),
                "--attach-duration-msec",
                "3000",
                "--kernel-trace",
                "-d",
                str(d),
                "-o",
                "run",
            ],
            env=self.env,
            timeout=60,
            out=al,
        )
        trc = lc.shell_rc(t.wait())
        a = lc.read(al)
        lc.log(
            f"at07 non-root attach rc={rc} target_rc={trc} target_steps={lc.read(f).count('STEP')} "
            f"names_cause={lc.count_lines(a, r'PTRACE_SEIZE|Operation not permitted')} "
            f"hint={lc.count_lines(a, r'ptrace_scope|as root|sudo|CAP_SYS_PTRACE')} traceback={a.count('Traceback')}"
        )
        for x in [x for x in a.splitlines() if re.match(r"^E[0-9]{4} ", x)][:2] + a.splitlines()[-2:]:
            lc.log(x[:200])
        lc.rm(d)

    def at08(self) -> None:
        f, d = self.out / "at08.log", self.out / "at08"
        self.sudo_rm(d)
        before = rc_config_dirs()  # rocprof-compute's temporary configs of other sessions stay untouched
        t = self.start_target(f, 40, 200, 0, True)
        time.sleep(8)
        rc = lc.run(
            [
                *self.rp,
                "--attach",
                str(t.pid),
                "--attach-duration-msec",
                "10000",
                "--pmc",
                "SQ_WAVES",
                "--output-format",
                "csv",
                "-d",
                str(d),
                "-o",
                "run",
            ],
            env=self.env,
            timeout=120,
            out=self.out / "at08_rocprofv3.log",
        )
        trc, th = waits.wait_or_kill(t, TARGET_LIMIT_S)
        n = sum(self.sudo_rows(d, "*counter_collection.csv"))
        txt = lc.read(f)
        lc.log(
            f"at08 pmc rc={rc} counter_rows={n} before={med(f, 3, 8)} during={med(f, 11, 18)} "
            f"after={med(f, 22, 40)} target_rc={trc} target_hung={th} "
            f"pkl_errors={lc.count_lines(txt, r'(?i)pkl|Permission denied')}"
        )
        if trc not in (0, None):
            for x in txt.splitlines()[-8:]:
                lc.log("  target: " + x[:200])
        # rocprof-compute --attach-pid with a single-pass set, as root; the target runs as the user, then as root
        for owner in ("user", "root"):
            lf, w = self.out / f"at08_rc_{owner}.log", self.out / f"at08_rc_{owner}"
            self.sudo_rm(w)
            w.mkdir(parents=True)
            if owner == "user":
                tp = self.start_target(lf, 40, 200, 0, True)
                tpid = tp.pid
            else:
                tp, tpid = self.start_root_target(lf, 40, 200, 0)
            time.sleep(8)
            rcr = lc.run(
                [
                    *self.su,
                    f"ROCR_VISIBLE_DEVICES={self.a.gpu}",
                    f"{self.a.rocm}/bin/rocprof-compute",
                    "profile",
                    "-n",
                    "at08",
                    "--no-roof",
                    "--set",
                    "launch_stats",
                    "--attach-pid",
                    str(tpid),
                    "--attach-duration-msec",
                    "10000",
                ],
                env=self.env,
                timeout=600,
                cwd=w,
                out=self.out / f"at08_rc_{owner}_tool.log",
            )
            trc, th = waits.wait_or_kill(tp, TARGET_LIMIT_S, [tpid] if tpid else [])
            txt = lc.read(lf)
            script = (
                f"for f in $(find {w} -name 'results_pmc_perf*.csv*' 2>/dev/null); do zcat -f \"$f\" | "
                "tail -n +2 | wc -l; done"
            )
            _rc, so, _ = lc.capture([*lc.sudo_prefix(), "sh", "-c", script], env=self.env, timeout=300)
            rows = sum(int(x) for x in so.split() if x.isdigit())
            lc.log(
                f"at08 compute_{owner} rc={rcr} counter_rows={rows} target_done={lc.count_lines(txt, '^DONE')} "
                f"target_aborted={lc.count_lines(txt, 'SIGABRT|terminate called')} target_found={1 if tpid else 0} "
                f"target_rc={trc} target_hung={th}"
            )
        new = new_rc_config_dirs(before, rc_config_dirs())
        if new:
            lc.run([*lc.sudo_prefix(), "rm", "-rf", "--", *new], env=self.env, timeout=60)

    def at09(self) -> None:
        f, d = self.out / "at09.log", self.out / "at09"
        self.sudo_rm(d)
        t = self.start_target(f, 60, 200, 0, True)
        time.sleep(5)
        al = self.out / "at09_rocprofv3.log"
        lf = open(al, "w")  # noqa: SIM115 - closed below
        ap = subprocess.Popen(
            [
                *self.rp,
                "--attach",
                str(t.pid),
                "--attach-duration-msec",
                "20000",
                "--kernel-trace",
                "--output-format",
                "csv",
                "-d",
                str(d),
                "-o",
                "run",
            ],
            env=self.env,
            stdout=lf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        lf.close()
        time.sleep(8)
        t.send_signal(signal.SIGTERM)
        trc = lc.shell_rc(t.wait())
        try:
            arc = lc.shell_rc(ap.wait(timeout=120))
        except subprocess.TimeoutExpired:
            lc.run([*lc.sudo_prefix(), "kill", "-9", str(ap.pid)], env=self.env, timeout=30)
            arc = lc.shell_rc(ap.wait())
        lc.log(f"at09 rocprofv3_rc={arc}")
        n = sum(self.sudo_rows(d, "*kernel_trace.csv"))
        last = [x for x in lc.read(f).splitlines() if "STEP" in x][-1:]
        lc.log(
            f"at09 target_rc={trc} kernels_written={n} attached={lc.read(al).count(':: success')} "
            f"last_step={(last[0] if last else '')[:80]}"
        )


def rss(pid: int) -> int:
    m = re.search(r"VmRSS:\s+(\d+)", lc.read(f"/proc/{pid}/status"))
    return int(m.group(1)) if m else 0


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
    at = At(a)
    for b in (at.b, at.cm):
        if not os.access(b, os.X_OK):
            lc.log(f"LAB_INFRA_ERROR missing_binary={b}")
            return 1
    for c in a.cases or ["at01", "at02", "at03", "at04", "at07", "at08", "at09"]:
        getattr(at, c)()
        lc.log(f"[{time.strftime('%H:%M:%S')}] case {c} done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

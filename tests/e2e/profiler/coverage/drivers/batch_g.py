# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Profiler effects seen from the driver side, node side.

  batch_g.py --rocm R --out O --gpu G [--gpu2 G2] --hw HW.json --bin BUILD_DIR [phases...]

drv     driver work per profiler mode (bpftrace on KFD functions and tracepoints, run-list update time)
fp      GPU-side footprint per mode (KFD sysfs per-process files, debugfs mqds)
c12     SQ_WAVES against SQ_WAVES_SAVED/RESTORED per dispatch while a neighbour starts and exits processes
pcs2    two processes PC-sampling at once (same GPU, different GPUs)
evict   TTM eviction under --kfd-trace (driver tracepoints as the reference)
dyndbg  driver messages while the profiler fills the KFD event table (kfd_events.c dynamic debug)
gdb     rocgdb attaching to a process under PC sampling, and PC sampling started under rocgdb
tools   HSA_TOOLS_LIB with a second tool, and a failing tool load
perf    host-side cost per mode (perf stat)
Every phase but tools needs root or passwordless sudo (bpftrace, debugfs, dynamic debug, rocgdb attach, perf).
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
import waits

KFD_COUNT_BT = r"""
kprobe:kfd_ioctl_create_queue, kprobe:kfd_ioctl_destroy_queue,
kprobe:create_queue_cpsch, kprobe:destroy_queue_cpsch, kprobe:execute_queues_cpsch,
kprobe:evict_process_queues_cpsch, kprobe:kfd_event_create, kprobe:kfd_signal_event_interrupt,
kprobe:kfd_ioctl_set_trap_handler, kprobe:kfd_process_set_trap_pc_sampling_flag,
tracepoint:amdkfd:kfd_map_memory_to_gpu_start, tracepoint:amdkfd:kfd_evict_process_worker_start,
tracepoint:amdkfd:kfd_restore_process_worker_start, tracepoint:amdgpu:amdgpu_bo_create,
tracepoint:amdgpu:amdgpu_bo_move
{ @calls[probe] = count(); }
kprobe:execute_queues_cpsch { @t[tid] = nsecs; }
kretprobe:execute_queues_cpsch /@t[tid]/
{
    @execute_us = hist((nsecs - @t[tid]) / 1000);
    @execute_total_us = sum((nsecs - @t[tid]) / 1000);
    delete(@t[tid]);
}
interval:ms:200 /@ready == 0/ { printf("READY\n"); @ready = 1; }
interval:s:1 /@ready == 1/ { @secs = @secs + 1; if (@secs >= $1) { exit(); } }
"""
BT_ORDER = (
    ("kfd_ioctl_create_queue", "q_create"),
    ("kfd_ioctl_destroy_queue", "q_destroy"),
    ("execute_queues_cpsch", "runlist"),
    ("evict_process_queues_cpsch", "evict_q"),
    ("kfd_event_create", "events"),
    ("kfd_signal_event_interrupt", "event_irq"),
    ("kfd_ioctl_set_trap_handler", "trap_set"),
    ("kfd_process_set_trap_pc_sampling_flag", "pcs_flag"),
    ("kfd_map_memory_to_gpu_start", "map_mem"),
    ("kfd_evict_process_worker_start", "evict_worker"),
    ("kfd_restore_process_worker_start", "restore_worker"),
    ("amdgpu_bo_create", "bo_create"),
    ("amdgpu_bo_move", "bo_move"),
)
PCS = "--pc-sampling-unit time --pc-sampling-method host_trap --pc-sampling-interval 1000"
PCS_ENV = {"ROCPROFILER_PC_SAMPLING_BETA_ENABLED": "on"}
# gdb's line when the kernel refuses to let it ptrace the target (no CAP_SYS_PTRACE under Yama ptrace_scope 1)
PTRACE_DENIED = r"^ptrace: Operation not permitted"
# LD_DEBUG=files: the dynamic loader opened the debug agent ("file=<path>/librocm-debug-agent.so.N [0];  ...")
AGENT_LOADED = re.compile(r"file=\S*librocm-debug-agent\S*\s+\[\d+\];")


def bt_sum(path: Path) -> str:
    t = lc.read(path)
    c = {m.group(1).split(":")[-1]: int(m.group(2)) for m in re.finditer(r"@calls\[(\S+)\]: (\d+)", t)}
    tot = re.search(r"@execute_total_us: (\d+)", t)
    if not c:
        last = (t.strip().splitlines() or ["no_output"])[-1][:80].replace(" ", "_")
        return f"bpftrace_failed={last}"
    return " ".join(f"{s}={c.get(k, 0)}" for k, s in BT_ORDER) + f" runlist_total_us={tot.group(1) if tot else 0}"


def host_trap_rows(d: Path) -> int:
    return sum(len(lc.csv_rows(f)) for f in d.rglob("*host_trap.csv")) if d.is_dir() else 0


class Batch:
    def __init__(self, a):
        self.a = a
        self.hw = lc.Hw(a.hw)
        self.out = Path(a.out)
        self.env = lc.base_env(a.rocm)
        self.env.pop("ROCR_VISIBLE_DEVICES", None)
        self.v3 = f"{a.rocm}/bin/rocprofv3"
        self.fa, self.at = f"{a.bin}/feat_app", f"{a.bin}/attach_target"
        self.pf, self.ve = f"{a.bin}/pmc_fixed", f"{a.bin}/vram_evict"
        self.waves = 304 * 256 // int(self.hw.get("wave_size", 64) or 64)
        self.bt_file = self.out / "kfd_count.bt"
        self.bt_file.write_text(KFD_COUNT_BT)
        self.bt: subprocess.Popen | None = None

    def genv(self, g: str | None = None, extra: dict | None = None) -> dict:
        return dict(self.env, ROCR_VISIBLE_DEVICES=g or self.a.gpu, **(extra or {}))

    def prefix(self, m: str, d: Path) -> tuple[list[str], dict]:
        csv = ["-f", "csv", "-d", str(d), "-o", "run", "--"]
        se = self.hw.se_all
        return {
            "none": ([], {}),
            "plain": ([], {}),
            "attach_ready": ([], {"ROCP_TOOL_ATTACH": "1"}),
            "kt": ([self.v3, "--kernel-trace", *csv], {}),
            "kt_legacy": ([self.v3, "--kernel-trace", "--hip-runtime-trace", *csv], {}),
            "sys": ([self.v3, "--sys-trace", *csv], {}),
            "pmc": ([self.v3, "--pmc", "SQ_WAVES", *csv], {}),
            "pcs": ([self.v3, *PCS.split(), *csv], PCS_ENV),
            "att": (
                [
                    self.v3,
                    "--att",
                    "--att-shader-engine-mask",
                    se,
                    "--kernel-include-regex",
                    "k_scratch",
                    "-d",
                    str(d),
                    "-o",
                    "run",
                    "--",
                ],
                {},
            ),
            "spm": (
                [
                    self.v3,
                    "--spm-beta-enabled",
                    "--spm",
                    "SQ_WAVES",
                    "SQ_BUSY_CYCLES",
                    "--spm-sample-interval",
                    "8192",
                    "--spm-sample-interval-unit",
                    "sclk_cycles",
                    "-d",
                    str(d),
                    "-o",
                    "run",
                    "--",
                ],
                {},
            ),
        }[m]

    def bt_start(self, path: Path, secs: int) -> None:
        lf = open(path, "w")  # noqa: SIM115 - closed below
        self.bt = subprocess.Popen(
            [*lc.sudo_prefix(), "bpftrace", str(self.bt_file), str(secs)],
            stdout=lf,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        lf.close()
        for _ in range(300):
            if "READY" in lc.read(path) or self.bt.poll() is not None:
                break
            time.sleep(0.2)
        time.sleep(0.5)

    def bt_stop(self) -> None:
        if self.bt is not None:
            try:
                self.bt.wait(timeout=180)
            except subprocess.TimeoutExpired:
                lc.run([*lc.sudo_prefix(), "kill", str(self.bt.pid)], env=self.env, timeout=30)
                self.bt.wait()
            self.bt = None

    def target_pid(self, log_path: Path, launcher: subprocess.Popen, app: str) -> int | None:
        """Wait up to 60 s for the target's first STEP line, then its pid."""
        for _ in range(600):
            if re.search(r"^STEP", lc.read(log_path), re.M):
                break
            time.sleep(0.1)
        time.sleep(2)
        for p in [launcher.pid, *children(launcher.pid)]:
            if cmdline(p).startswith(app):
                return p
        return None

    def spawn(self, argv: list[str], env: dict, log_path: Path) -> subprocess.Popen:
        lf = open(log_path, "w")  # noqa: SIM115 - closed below
        p = subprocess.Popen(argv, env=env, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        lf.close()
        return p

    # ------------------------------------------------------------------------------------------------ phases
    def drv(self) -> None:
        for m in self.hw.modes("none", "attach_ready", "kt", "kt_legacy", "sys", "pmc", "pcs", "att", "spm"):
            d = lc.fresh_dir(self.out / f"drv_{m}")
            lc.idle_check(f"drv_{m}_before")
            self.bt_start(d / "bt.txt", 30 if m == "spm" else 12)
            t0 = time.time()
            pre, extra = self.prefix(m, d / "out")
            rc = lc.run([*pre, self.fa], env=self.genv(extra=extra), timeout=1800, out=d / "app.log")
            self.bt_stop()
            lc.idle_check(f"drv_{m}_after")
            if m == "spm":
                lc.spm_after()
            lc.log(f"drv mode={m} rc={rc} wall_s={lc.wall_since(t0)} {bt_sum(d / 'bt.txt')}")
            lc.drop_out(d / "out")

    def fp(self) -> None:
        why = lc.kfd_proc_unavailable()
        if why:  # the KFD columns would be read under container pids, which KFD sysfs does not list
            lc.log(f"fp unavailable why=[{why}]")
            return
        for m in self.hw.modes("none", "attach_ready", "kt", "kt_legacy", "pmc", "pcs", "att", "spm"):
            d = lc.fresh_dir(self.out / f"fp_{m}")
            pre, extra = self.prefix(m, d / "out")
            w = self.spawn([*pre, self.at, "10", "200"], self.genv(extra=extra), d / "app.log")
            p = self.target_pid(d / "app.log", w, self.at)
            if p:
                pd = lc.KFD_PROC / str(p)
                q = len(list((pd / "queues").iterdir())) if (pd / "queues").is_dir() else 0
                vram = sum(int(lc.read(f).strip() or 0) for f in pd.glob("vram_*")) / 1048576
                ev = sum(int(lc.read(f).strip() or 0) for f in pd.glob("stats_*/evicted_ms"))
                rss = re.search(r"VmRSS:\s+(\d+)", lc.read(f"/proc/{p}/status"))
                thr = len(list(Path(f"/proc/{p}/task").iterdir())) if Path(f"/proc/{p}/task").is_dir() else 0
                _rc, mq, _ = lc.capture(
                    [*lc.sudo_prefix(), "cat", "/sys/kernel/debug/kfd/mqds"], env=self.env, timeout=60
                )
                sec = proc_section(mq, p)
                (d / "mqds_proc.txt").write_text("\n".join(sec[:400]))
                types = collections.Counter(lc.read(f).strip() for f in pd.glob("queues/*/type"))
                tstr = " ".join(f"{n} {t}" for t, n in sorted(types.items()))
                rc, hung = waits.wait_or_kill(w, 300)
                lc.log(
                    f"fp mode={m} rc={rc} hung={hung} kfd_queues={q} "
                    f"mqds_for_pid={sum('queue on device' in x for x in sec)} "
                    f"vram_mib={vram:.0f} evicted_ms={ev} host_rss_mib={int(rss.group(1)) // 1024 if rss else 0} "
                    f"threads={thr} queue_types=[ {tstr} ]"
                )
            else:
                rc, hung = waits.wait_or_kill(w, 300)
                lc.log(f"fp mode={m} target not found rc={rc} hung={hung}")
            if m == "spm":
                lc.spm_after()
            lc.drop_out(d / "out")

    def c12(self) -> None:
        g, w = self.a.gpu, self.waves
        for nb in ("none", "churn"):
            d = lc.fresh_dir(self.out / f"c12_{nb}")
            stop = Path(tempfile.gettempdir()) / f"c12stop_{os.getpid()}"
            lc.rm(stop)
            lc.idle_check(f"c12_{nb}_before")
            self.bt_start(d / "bt.txt", 25)
            count = {"k": 0}
            th = None
            if nb == "churn":
                import threading

                def churn(count=count, stop=stop):
                    while not stop.exists():
                        lc.run([self.pf, "a", "5", "1000"], env=self.genv(g), timeout=600)
                        count["k"] += 1

                th = threading.Thread(target=churn, daemon=True)
                th.start()
                time.sleep(2)
            rc = lc.run(
                [
                    self.v3,
                    "--pmc",
                    "SQ_WAVES",
                    "SQ_WAVES_SAVED",
                    "SQ_WAVES_RESTORED",
                    "-f",
                    "csv",
                    "-d",
                    str(d / "out"),
                    "-o",
                    "run",
                    "--",
                    self.pf,
                    "a",
                    "8000",
                    "20000",
                ],
                env=self.genv(g),
                timeout=1800,
                out=d / "app.log",
            )
            stop.touch()
            if th is not None:
                th.join()
            self.bt_stop()
            lc.idle_check(f"c12_{nb}_after")
            f = lc.find_first(d / "out", "*counter_collection.csv")
            dd: dict = collections.defaultdict(dict)
            for r in lc.csv_rows(f):
                if "fixed_waves" in r["Kernel_Name"]:
                    dd[r["Dispatch_Id"]][r["Counter_Name"]] = float(r["Counter_Value"])
            v = list(dd.values())
            dbl = [x for x in v if x.get("SQ_WAVES") == 2 * w]
            ok = [x for x in v if x.get("SQ_WAVES") == w]
            rest = [x for x in v if x.get("SQ_WAVES_RESTORED", 0) > 0]
            both = [x for x in dbl if x.get("SQ_WAVES_RESTORED", 0) > 0]

            def whole(x):
                return x.get("SQ_WAVES") in (w, 2 * w)

            net_wrong = [x for x in v if x.get("SQ_WAVES", 0) - x.get("SQ_WAVES_RESTORED", 0) != w]
            part = [x for x in v if not whole(x)]
            nwv = sorted(
                collections.Counter(x.get("SQ_WAVES", 0) - x.get("SQ_WAVES_RESTORED", 0) for x in net_wrong).items()
            )[:5]
            pv = sorted(
                collections.Counter(
                    (int(x.get("SQ_WAVES", 0)), int(x.get("SQ_WAVES_RESTORED", 0))) for x in part
                ).items()
            )[:5]
            rv = sorted(collections.Counter(x.get("SQ_WAVES_RESTORED", 0) for x in dbl).items())[:5]
            sv = sorted(collections.Counter(x.get("SQ_WAVES_SAVED", 0) for x in dbl).items())[:5]
            lc.log(
                f"c12 neighbour={nb} rc={rc} neighbour_processes={count['k']} waves={w} dispatches={len(v)} "
                f"doubled={len(dbl)} "
                f"with_restored={len(rest)} doubled_and_restored={len(both)} partial={len(part)} "
                f"net_waves_wrong={len(net_wrong)} net_wrong_whole={sum(1 for x in net_wrong if whole(x))} "
                f"net_wrong_partial={sum(1 for x in net_wrong if not whole(x))} net_wrong_values={nwv} "
                f"partial_values={pv} restored_values_on_doubled={rv} saved_values_on_doubled={sv} "
                f"restored_on_normal={sum(1 for x in ok if x.get('SQ_WAVES_RESTORED', 0) > 0)} | "
                f"{bt_sum(d / 'bt.txt')}"
            )
            lc.rm(stop)

    def pcs2(self) -> None:
        g, g2 = self.a.gpu, self.a.gpu2 or self.a.gpu
        for pair in ("same", "diff"):
            d = lc.fresh_dir(self.out / f"pcs2_{pair}")
            gb = g2 if pair == "diff" else g
            csv = ["-f", "csv", "-o", "run", "--"]
            pa = self.spawn(
                [self.v3, *PCS.split(), "-d", str(d / "a"), *csv, self.at, "15", "200"],
                self.genv(g, PCS_ENV),
                d / "a.log",
            )
            time.sleep(5)
            rb = lc.run(
                [self.v3, *PCS.split(), "-d", str(d / "b"), *csv, self.at, "5", "200"],
                env=self.genv(gb, PCS_ENV),
                timeout=600,
                out=d / "b.log",
            )
            ra = lc.shell_rc(pa.wait())
            msg = [
                x
                for x in lc.read(d / "b.log").splitlines()
                if re.search(r"busy|EBUSY|in use|failed|error|unavailable|not", x, re.I)
            ][:2]
            msg = [x[:160] for x in msg if "Opened result" not in x]
            lc.log(
                f"pcs2 gpus={pair} rc_a={ra} rc_b={rb} samples_a={host_trap_rows(d / 'a')} "
                f"samples_b={host_trap_rows(d / 'b')} b_message=[{' '.join(msg)}]"
            )

    def evict(self) -> None:
        g = self.a.gpu
        d = lc.fresh_dir(self.out / "evict")
        gb = int(0.6 * float(self.hw.get("mem_gb", 0) or 0))
        evg = str(gb if 0 < gb < 150 else 150)
        self.bt_start(d / "bt.txt", 90)
        pv = self.spawn(
            [
                self.v3,
                "--kfd-trace",
                "--kernel-trace",
                "-d",
                str(d / "out"),
                "-o",
                "run",
                "--",
                self.ve,
                "victim",
                evg,
                "40",
            ],
            self.genv(g),
            d / "victim.log",
        )
        for _ in range(300):
            if re.search(r"^READY", lc.read(d / "victim.log"), re.M):
                break
            time.sleep(0.5)
        time.sleep(3)
        rh = lc.run([self.ve, "hog", evg, "10"], env=self.genv(g), timeout=1800, out=d / "hog.log")
        rv, vh = waits.wait_or_kill(pv, 1800)
        self.bt_stop()
        db = lc.find_first(d / "out", "*.db")
        summary = db_summary(db) if db else "no_database"

        def tags(f):
            return " ".join(x for x in lc.read(f).splitlines() if re.search(r"READY|DONE|ALLOC", x))

        lc.log(
            f"evict victim_rc={rv} victim_hung={vh} hog_rc={rh} victim=[{tags(d / 'victim.log')}] "
            f"hog=[{tags(d / 'hog.log')}] "
            f"driver=[{bt_sum(d / 'bt.txt')}] profiler=[{summary[:400]}]"
        )

    def dyndbg(self) -> None:
        ctl = "/sys/kernel/debug/dynamic_debug/control"
        _lines, ok = klog()
        if not ok:
            lc.log("LAB_INFRA_ERROR kernel_log_not_readable")
            raise SystemExit(1)
        for m in ("none", "kt", "sys"):
            d = lc.fresh_dir(self.out / f"dyndbg_{m}")
            lc.idle_check(f"dyndbg_{m}_before")
            mark = klog_mark()
            try:
                why = dyn_on(ctl, self.env)
                if why:  # without the rule the kernel log cannot carry KFD's pr_debug lines: nothing would be observed
                    lc.log(f"dyndbg unavailable why=[{why}]")
                    return
                pre, extra = self.prefix(m, d / "out")
                # bounded below the case's stall limit, so the driver itself switches the rule off again
                rc = lc.run([*pre, self.fa], env=self.genv(extra=extra), timeout=DYNDBG_RUN_S, out=d / "app.log")
            finally:
                dyn(ctl, DYNDBG_OFF, self.env)
            new = klog_since(mark)
            (d / "dmesg.txt").write_text("\n".join(new) + ("\n" if new else ""))
            lc.idle_check(f"dyndbg_{m}_after")
            kinds = collections.Counter(re.sub(r"[0-9]+", "N", re.sub(r"^\[[^]]*\] ", "", x)) for x in new)
            kstr = ";".join(f"{n} {k[:110]}" for k, n in kinds.most_common(4))
            lc.log(
                f"dyndbg mode={m} rc={rc} new_kernel_lines={len(new)} "
                f"limit_reached={sum('limit was reached' in x for x in new)} kinds=[{kstr}]"
            )
            lc.drop_out(d / "out")

    def dyndbg_off(self) -> None:
        """Switch the kfd_events.c rule off (the case runs this after the driver, also when the driver was killed)."""
        ok = dyn("/sys/kernel/debug/dynamic_debug/control", DYNDBG_OFF, self.env)
        lc.log(f"dyndbg_restore rule_off={int(ok)}")  # not a "dyndbg " mode line of the oracle

    def gdb(self) -> None:
        g = self.a.gpu
        rocgdb = f"{self.a.rocm}/bin/rocgdb"
        for m in self.hw.modes("plain", "pcs"):
            d = lc.fresh_dir(self.out / f"gdb_{m}")
            if m == "pcs":
                argv = [
                    self.v3,
                    *PCS.split(),
                    "-f",
                    "csv",
                    "-d",
                    str(d / "out"),
                    "-o",
                    "run",
                    "--",
                    self.at,
                    "20",
                    "200",
                ]
                w = self.spawn(argv, self.genv(g, PCS_ENV), d / "app.log")
            else:
                w = self.spawn([self.at, "20", "200"], self.genv(g), d / "app.log")
            p = self.target_pid(d / "app.log", w, self.at)
            if not p:
                lc.log(f"gdb target={m} target_found=0")
                w.wait()
                continue
            rg = lc.run(
                [
                    *lc.sudo_prefix(),
                    "env",
                    f"PATH={self.env['PATH']}",
                    f"LD_LIBRARY_PATH={self.env['LD_LIBRARY_PATH']}",
                    "timeout",
                    "90",
                    rocgdb,
                    "-p",
                    str(p),
                    "-batch",
                    "-ex",
                    "info agents",
                    "-ex",
                    "info queues",
                    "-ex",
                    "detach",
                ],
                env=self.env,
                timeout=150,
                out=d / "gdb.log",
            )
            ra = lc.shell_rc(w.wait())
            gl = lc.read(d / "gdb.log")
            says = [
                x[:120]
                for x in gl.splitlines()
                if re.search(r"agent|queue|error|warning|cannot|denied|not supported|sampl", x, re.I)
            ][:4]
            lc.log(
                f"gdb target={m} gdb_rc={rg} target_rc={ra} steps={lc.count_lines(lc.read(d / 'app.log'), '^STEP')} "
                f"samples={host_trap_rows(d / 'out')} agents={gl.count('AMDGPU Agent')} "
                f"enable_debug_failed={gl.count('enable_debug failed')} "
                f"ptrace_denied={lc.count_lines(gl, PTRACE_DENIED)} gdb_says=[{';'.join(says)}]"
            )
        # the other order: the program starts under rocgdb (debug trap on first), then rocprofv3 asks for PC sampling
        if "pcs" in self.hw.modes("pcs"):
            d = lc.fresh_dir(self.out / "gdb_launch")
            rg = lc.run(
                [
                    rocgdb,
                    "-batch",
                    "-ex",
                    "set confirm off",
                    "-ex",
                    "run",
                    "--args",
                    lc.sys_python(),
                    self.v3,
                    *PCS.split(),
                    "-f",
                    "csv",
                    "-d",
                    str(d / "out"),
                    "-o",
                    "run",
                    "--",
                    self.at,
                    "3",
                    "200",
                ],
                env=self.genv(g, PCS_ENV),
                timeout=300,
                out=d / "gdb.log",
            )
            gl = lc.read(d / "gdb.log")
            says = [x[:140] for x in gl.splitlines() if re.match(r"^E[0-9]{4} ", x) and "Opened result" not in x][:2]
            lc.log(
                f"gdb target=launch_under_gdb gdb_rc={rg} steps={lc.count_lines(gl, '^STEP')} "
                f"samples={host_trap_rows(d / 'out')} "
                f"not_supported={gl.count('not supported on any of the agents')} "
                f"names_debugger={lc.count_lines(gl, r'(?i)rocgdb|debugger|debug trap')} gdb_says=[{';'.join(says)}]"
            )

    def tools(self) -> None:
        g = self.a.gpu
        d = lc.fresh_dir(self.out / "tools")
        lib = f"{self.a.rocm}/lib/librocm-debug-agent.so"
        if not os.path.exists(lib):
            lc.log(f"tools debug_agent_missing lib={lib}")
            return
        # the dynamic loader's own record (LD_DEBUG=files, one file per process) proves the agent was loaded
        ld = d / "ld"
        ld.mkdir()
        ra = lc.run(
            [self.v3, "--kernel-trace", "-f", "csv", "-d", str(d / "a"), "-o", "run", "--", self.fa],
            env=self.genv(g, {"HSA_TOOLS_LIB": lib, "LD_DEBUG": "files", "LD_DEBUG_OUTPUT": str(ld / "ld")}),
            timeout=1800,
            out=d / "a.log",
        )
        ka = sum(len(lc.csv_rows(f)) for f in (d / "a").rglob("*kernel_trace.csv"))
        msgs = lc.count_lines(lc.read(d / "a.log"), r"(?i)debug.agent|rocm-debug-agent")
        loaded = sum(1 for f in ld.glob("ld*") if AGENT_LOADED.search(lc.read(f)))
        lc.log(f"tools debug_agent+rocprofv3 rc={ra} kernels={ka} agent_msgs={msgs} agent_loaded={loaded}")
        lc.drop_out(ld)
        rb = lc.run(
            [self.fa], env=self.genv(g, {"HSA_TOOLS_LIB": "/nonexistent/libfoo.so"}), timeout=600, out=d / "b.log"
        )
        rcc = lc.run(
            [self.fa],
            env=self.genv(g, {"HSA_TOOLS_LIB": "/nonexistent/libfoo.so", "HSA_TOOLS_REPORT_LOAD_FAILURE": "1"}),
            timeout=600,
            out=d / "c.log",
        )

        def other(f):
            return [x for x in lc.read(f).splitlines() if not re.match(r"^(EXPECT|DONE|COPY_ENQUEUE)", x)]

        cm = " ".join(x[:140] for x in other(d / "c.log")[:2])
        lc.log(f"tools missing_tool rc={rb} messages={len(other(d / 'b.log'))} | with_report rc={rcc} messages=[{cm}]")
        lc.drop_out(d / "a")

    def perf(self) -> None:
        g = self.a.gpu
        for r in (1, 2, 3):
            for m in self.hw.modes("none", "kt", "sys", "pmc", "pcs"):
                d = lc.fresh_dir(self.out / f"perf_{m}_r{r}")
                pre, extra = self.prefix(m, d / "out")
                envs = [f"{k}={v}" for k, v in extra.items()]
                rc = lc.run(
                    [
                        *lc.sudo_prefix(),
                        "env",
                        f"PATH={self.env['PATH']}",
                        f"LD_LIBRARY_PATH={self.env['LD_LIBRARY_PATH']}",
                        f"ROCR_VISIBLE_DEVICES={g}",
                        "HSA_DISABLE_COREDUMP_ON_EXCEPTION=1",
                        *envs,
                        "perf",
                        "stat",
                        "-x,",
                        "-e",
                        "task-clock,context-switches,cpu-migrations,page-faults",
                        "-o",
                        str(d / "perf.csv"),
                        *pre,
                        self.fa,
                    ],
                    env=self.env,
                    timeout=1800,
                    out=d / "app.log",
                )
                vals = []
                for x in lc.read(d / "perf.csv").splitlines():
                    p = x.split(",")
                    if len(p) > 2 and p[2]:
                        vals.append(f"{p[2]}={p[0]}")
                lc.log(f"perf mode={m} run{r} rc={rc} {' '.join(vals)}")
                lc.drop_out(d / "out")


def children(pid: int) -> list[int]:
    try:
        return [int(x) for x in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]
    except OSError:
        return []


def cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
    except OSError:
        return ""


def proc_section(mqds: str, pid: int) -> list[str]:
    """Lines of /sys/kernel/debug/kfd/mqds under 'Process <pid> ...' up to the next 'Process ' line."""
    out, on = [], False
    for x in mqds.splitlines():
        if x.startswith(f"Process {pid} "):
            on = True
            continue
        if x.startswith("Process "):
            on = False
        if on:
            out.append(x)
    return out


def db_summary(db: Path) -> str:
    import sqlite3

    parts = []
    try:
        c = sqlite3.connect(db)
        parts.append(f"regions: {c.execute('select category, count(*) from regions group by category').fetchall()}")
        parts.append(f"kernels: {c.execute('select count(*) from kernels').fetchone()}")
        names = [
            r[0]
            for r in c.execute("select name from sqlite_master where type in ('table','view') and name " "like '%kfd%'")
        ]
        for t in names:
            try:
                parts.append(f"{t} {c.execute(f'select count(*) from {t!r}').fetchone()}")  # nosec B608 - db names
            except sqlite3.Error as e:
                parts.append(f"{t} {e}")
    except sqlite3.Error as e:
        parts.append(f"db_error {e}")
    return " ".join(parts)


def klog() -> tuple[list[str], bool]:
    """(kernel-log lines, readable): node_helper klog."""
    return lc.kernel_log.lines()


def klog_mark() -> float:
    return lc.kernel_log.mark() or 0.0


def klog_since(mark: float) -> list[str]:
    return lc.kernel_log.since(mark, limit=1 << 30) or []


DYNDBG_OFF = "file kfd_events.c -p"
DYNDBG_RUN_S = 300  # each feat_app run of dyndbg; below the case's 600 s stall limit


def dyn(ctl: str, rule: str, env: dict) -> bool:
    r = subprocess.run(
        [*lc.sudo_prefix(), "tee", ctl], input=rule, text=True, capture_output=True, env=env, check=False
    )
    return r.returncode == 0


def dyn_on(ctl: str, env: dict) -> str:
    """Enable KFD's kfd_events.c pr_debug lines; '' when the control file took the rule and lists it as enabled, else
    why not (debugfs not mounted or not writable here, or no such call sites in this kernel)."""
    if not dyn(ctl, "file kfd_events.c +p", env):
        return f"dynamic_debug_not_writable({ctl})"
    _rc, so, _ = lc.capture([*lc.sudo_prefix(), "grep", "kfd_events.c", ctl], env=env, timeout=60)
    return "" if rule_active(so) else "dynamic_debug_rule_not_active(kfd_events.c)"


def rule_active(control: str) -> bool:
    """A kfd_events.c call site of the dynamic-debug control file has the p flag ('<file>:<line> [<module>]<function>
    =<flags> "<format>"')."""
    return bool(re.search(r"kfd_events\.c:\d+ \S+ =[a-z_]*p[a-z_]* ", control))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--gpu2", default="")
    ap.add_argument("--hw")
    ap.add_argument("--bin", required=True)
    ap.add_argument("phases", nargs="*")
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    bt = Batch(a)
    for b in (bt.fa, bt.at, bt.pf, bt.ve):
        if not os.access(b, os.X_OK):
            lc.log(f"LAB_INFRA_ERROR missing_binary={b}")
            return 1
    for ph in a.phases or ["drv", "fp", "c12", "pcs2", "evict", "dyndbg", "gdb", "tools", "perf"]:
        getattr(bt, ph)()
        lc.log(f"[{time.strftime('%T')}] case {ph} done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

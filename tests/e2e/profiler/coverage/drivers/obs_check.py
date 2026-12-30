# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Independent observations of what each profiler mode does, from the driver and the OS, node side.

  obs_check.py --rocm R --out O --gpu G --hw HW.json --bin BUILD_DIR [occ] [cg] [evict]

occ    per-process CU occupancy sampled from KFD sysfs (cu_occupancy) on a 4-stream workload, per mode
cg     CPU time of the whole process tree from a cgroup v2 scope (cpu.stat) and CPU pressure, per mode
Where occ or cg cannot observe anything on this node (occ: a pid namespace other than the host's, whose pids KFD sysfs
does not use; cg: no working ``systemd-run --user --scope`` with its scope under /sys/fs/cgroup/user.slice), it prints
one ``<case> unavailable why=[...]`` line instead of its runs.
evict  a busy victim's KFD evicted_ms while a neighbour starts and exits 10 processes, plain or profiled
"""

from __future__ import annotations

import argparse
import contextlib
import os
from pathlib import Path
import re
import subprocess
import threading
import time

import labcommon as lc

PCS = "--pc-sampling-beta-enabled --pc-sampling-unit time --pc-sampling-method host_trap --pc-sampling-interval 1000"
SPM = "--spm-beta-enabled --spm SQ_WAVES --spm-sample-interval 8192 --spm-sample-interval-unit sclk_cycles"


def prefix(v3: str, m: str, d: Path) -> list[str]:
    opts = {
        "none": None,
        "kt": "--kernel-trace",
        "sys": "--sys-trace",
        "pmc": "--pmc SQ_WAVES",
        "pcs": PCS,
        "att": "--att",
        "spm": SPM,
    }[m]
    return [] if opts is None else [v3, *opts.split(), "-d", str(d), "-o", "run", "--"]


def children(pid: int) -> list[int]:
    try:
        return [int(x) for x in Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]
    except OSError:
        return []


def kfd_pid(p: int) -> int | None:
    """Wait up to 60 s until the launched process (or its exec'd child) has a KFD entry."""
    for _ in range(3000):
        for c in [p, *children(p)]:
            if (lc.KFD_PROC / str(c)).is_dir():
                return c
        time.sleep(0.02)
    return None


def popen(argv: list[str], env: dict, log_path: Path) -> subprocess.Popen:
    lf = open(log_path, "w")  # noqa: SIM115 - closed with the process
    p = subprocess.Popen(argv, env=env, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    lf.close()
    return p


def hipfail(log_path: Path) -> str:
    """' hipfail=<step>' when opt_app reported a failed HIP call in this run's log, else ''."""
    m = re.search(r"^HIPFAIL step=(\S*)", lc.read(log_path), re.M)
    return f" hipfail={m.group(1) or '?'}" if m else ""


def unprofiled_logs(out: Path) -> list[Path]:
    """Logs of the runs without a profiler: the unprofiled occ and cg modes, every victim, the plain neighbours."""
    return [
        *out.glob("occ_none/app.log"),
        *out.glob("cg_none/app.log"),
        *out.glob("evict_*/victim.log"),
        *out.glob("evict_plain/nb*.log"),
    ]


def occ_unavailable() -> str:
    """Why KFD's per-process sysfs cannot be read for the processes started here ('' when it can)."""
    return lc.kfd_proc_unavailable()


def scope_dir(unit: str) -> Path | None:
    hits = [x for x in Path("/sys/fs/cgroup/user.slice").glob(f"**/{unit}.scope") if x.is_dir()]
    return hits[0] if hits else None


def cg_unavailable(env: dict) -> str:
    """Why a transient systemd user scope cannot be made and read here ('' when it can): a short command in its own
    scope must exit 0 and its scope must appear under /sys/fs/cgroup/user.slice."""
    unit = f"rpo_cg_probe_{os.getpid()}"
    argv = ["systemd-run", "--user", "--scope", "--quiet", f"--unit={unit}", "sleep", "1"]
    try:
        p = subprocess.Popen(argv, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    except OSError as e:
        return f"systemd-run cannot start: {e}"
    seen = None
    for _ in range(40):
        seen = seen or scope_dir(unit)
        if seen or p.poll() is not None:
            break
        time.sleep(0.05)
    said, _ = p.communicate(timeout=60)
    first = next((x.strip() for x in said.splitlines() if x.strip()), "")[:200]
    if p.returncode != 0:
        return f"systemd-run --user --scope failed (rc {p.returncode}): {first or 'no output'}"
    if seen is None:
        return "systemd-run --user --scope ran, but its scope is not under /sys/fs/cgroup/user.slice here"
    return ""


def occ(a, hw, env, out, v3, b, gid) -> None:
    why = occ_unavailable()
    if why:
        lc.log(f"occ unavailable why=[{why}]")
        return
    for m in hw.modes("none", "kt", "sys", "pmc", "att"):
        d = lc.fresh_dir(out / f"occ_{m}")
        t0 = time.time()
        p = popen([*prefix(v3, m, d / "out"), b, "conc"], env, d / "app.log")
        k = kfd_pid(p.pid)
        if k is None:
            lc.log(f"occ {m} kfd_process_not_found")
            p.wait()
            continue
        f = lc.KFD_PROC / str(k) / f"stats_{gid}" / "cu_occupancy"
        vals = []
        while True:
            try:
                vals.append(int(f.read_text()))
            except (OSError, ValueError):
                break
            time.sleep(0.001)
        busy = sorted(v for v in vals if v > 0)

        def q(x, busy=busy):
            return busy[int(x * (len(busy) - 1))] if busy else 0

        rc = lc.shell_rc(p.wait())
        exp = " ".join(x for x in lc.read(d / "app.log").splitlines() if "EXPECT" in x)
        lc.log(
            f"occ {m} rc={rc} wall_s={time.time() - t0:.2f} samples={len(vals)} busy={len(busy)} "
            f"mean_busy={sum(busy) / max(1, len(busy)):.0f} p50={q(0.5)} p90={q(0.9)} max={q(1)}"
            f"{hipfail(d / 'app.log')} {exp}"
        )
        if m == "spm":
            lc.spm_after()
        lc.drop_out(d / "out")


def cg(a, hw, env, out, v3, b, gid) -> None:
    why = cg_unavailable(env)
    if why:
        lc.log(f"cg unavailable why=[{why}]")
        return
    for m in hw.modes("none", "kt", "sys", "pmc", "pcs"):
        d = lc.fresh_dir(out / f"cg_{m}")
        unit = f"rpo_cg_{m}_{os.getpid()}"
        p = popen(
            [
                "systemd-run",
                "--user",
                "--scope",
                "--quiet",
                f"--unit={unit}",
                "env",
                *prefix(v3, m, d / "out"),
                b,
                "many",
                "20000",
            ],
            env,
            d / "app.log",
        )
        cgd = None
        for _ in range(100):
            cgd = scope_dir(unit)
            if cgd:
                break
            time.sleep(0.05)
        last = ""
        while p.poll() is None:
            if cgd is not None:
                s = " ".join(
                    x for x in lc.read(cgd / "cpu.stat").splitlines() if re.match(r"(usage|user|system)_usec", x)
                )
                if s:
                    psi = re.search(
                        r"total=\d+", next((x for x in lc.read(cgd / "cpu.pressure").splitlines() if "some" in x), "")
                    )
                    last = f"{s} psi={psi.group(0) if psi else ''}"
            time.sleep(0.05)
        lc.log(f"cg {m} rc={lc.shell_rc(p.returncode)} scope={cgd or 'none'}{hipfail(d / 'app.log')} {last}")
        lc.drop_out(d / "out")


def evict(a, hw, env, out, v3, b, gid) -> None:
    why = occ_unavailable()
    if why:
        lc.log(f"evict unavailable why=[{why}]")
        return
    for nb in ("plain", "kt", "sys"):
        d = lc.fresh_dir(out / f"evict_{nb}")
        v = popen([b, "many", "4000000"], env, d / "victim.log")
        k = kfd_pid(v.pid)
        if k is None:
            with contextlib.suppress(OSError):
                v.kill()
            v.wait()
            lc.log(f"evict neighbour={nb} kfd_entry=missing victim_rc={v.returncode}")
            continue
        s = lc.KFD_PROC / str(k) / f"stats_{gid}" / "evicted_ms"
        last = {"v": 0}
        stop = threading.Event()

        def sample(s=s, last=last, stop=stop):
            while not stop.is_set():
                try:
                    last["v"] = int(s.read_text())
                except (OSError, ValueError):
                    return
                time.sleep(0.02)

        th = threading.Thread(target=sample, daemon=True)
        th.start()
        time.sleep(1)
        e0 = last["v"]
        time.sleep(2)
        e_idle = last["v"]
        i = 0
        rcs, steps = [], []
        for i in range(1, 11):
            nd = d / f"nb{i}"
            argv = (
                [b, "many", "10"] if nb == "plain" else [*prefix(v3, nb if nb == "kt" else "sys", nd), b, "many", "10"]
            )
            rcs.append(lc.run(argv, env=env, timeout=600, out=d / f"nb{i}.log"))
            hf = hipfail(d / f"nb{i}.log")
            if hf:
                steps.append(f"{i}:{hf.split('=', 1)[1]}")
            if v.poll() is not None:
                break
        alive = "yes" if v.poll() is None else "no"
        e1 = last["v"]
        with contextlib.suppress(OSError):
            v.kill()
        v.wait()
        stop.set()
        lc.log(
            f"evict neighbour={nb} victim_alive_at_end={alive} evicted_ms_no_neighbour_2s={e_idle - e0} "
            f"evicted_ms_during_10_neighbours={e1 - e_idle} neighbour_runs={i} "
            f"neighbour_rcs={','.join(str(x) for x in rcs)} neighbour_hipfail={','.join(steps) or '-'}"
        )
        lc.drop_out(*(x for x in d.glob("nb*") if x.is_dir()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--hw")
    ap.add_argument("--bin", required=True)
    ap.add_argument("cases", nargs="*")
    a = ap.parse_args()
    hw = lc.Hw(a.hw)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    b = f"{a.bin}/opt_app"
    if not os.access(b, os.X_OK):
        lc.log(f"LAB_INFRA_ERROR missing_binary={b}")
        return 1
    env = lc.base_env(a.rocm, a.gpu)
    v3 = f"{a.rocm}/bin/rocprofv3"
    node = lc.gpu_node(a.gpu)
    gid = lc.gpu_id(a.gpu)
    lc.log(f"obs node={node.name if node else '?'} gpu_id={gid}")
    for c in a.cases or ["occ", "evict", "cg"]:
        {"occ": occ, "cg": cg, "evict": evict}[c](a, hw, env, out, v3, b, gid)
    lc.log("obs_check done")
    # opt_app prints HIPFAIL and exits 3 when a HIP call failed. In a run without a profiler (the unprofiled mode, the
    # victim, the plain neighbours) its timings and counts are not a measurement; in a profiled run the oracle judges
    # the exit status (a profiler that makes a HIP call fail is a finding)
    hf = [str(f) for f in unprofiled_logs(out) if re.search(r"^HIPFAIL", lc.read(f), re.M)][:3]
    if hf:
        lc.log(f"LAB_INFRA_ERROR opt_app_hip_call_failed_without_a_profiler({','.join(hf)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

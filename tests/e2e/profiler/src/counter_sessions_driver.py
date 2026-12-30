# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One order of the concurrent counter-session case (node side, standard library only).

  counter_sessions_driver.py --order O --dir D --gpu G --bin pmc_fixed --rocprofv3 R --waves W --tools DIR
                             --sys-run <rock dir>/bin/rocprof-sys-run

A device-wide counting session is root rocprof-sys-run with ROCPROFSYS_GPU_PERF_COUNTERS=SQ_WAVES around a pmc_fixed
process that only waits (as a site counter daemon runs); users are pmc_fixed runs, unprofiled or under
rocprofv3 --pmc SQ_WAVES. Each session and user is its own process group; one still running after LIMIT_S is stopped
through its process tree (node helper ``procs.ProcessTree``: SIGTERM, which sudo relays, then SIGKILL to every process
of the run, as root for the session's), so a rocprof-sys-run that sudo started in its own session (sudo's use_pty) and
its pmc_fixed do not stay on the GPU into the next order; the run's exit status is then 124. Orders:
  plain1 / pmc1      session first, then one user (unprofiled / --pmc), 4,000 dispatches
  plain2 / pmc2      session first, then two users at once
  pmc_first          a --pmc user (40,000 dispatches) first, the session 10 s later
  two_sessions       two device sessions, then one unprofiled user
Prints ``PROFILER_NODE_RESULT <json>``: exit codes (ru / ru2 users, rd / rd2 sessions), session_started (every
session printed READY), session totals, exact --pmc rows per user, whether each console names a conflict, and the
first SDK performance-level warning line in the order's consoles; for the control orders also the session's
capabilities (CAP_PERFMON, CAP_SYS_ADMIN) and the SDK's first device-lock permission warning.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import _node_helper_path  # puts the node_helper directory on sys.path
import procs

NODE_HELPER = _node_helper_path.HELPER
SYSENV = {
    "ROCPROFSYS_TRACE": "0",
    "ROCPROFSYS_PROFILE": "0",
    "ROCPROFSYS_USE_SAMPLING": "0",
    "ROCPROFSYS_USE_ROCPD": "1",
    "ROCPROFSYS_USE_PROCESS_SAMPLING": "1",
    "ROCPROFSYS_PROCESS_SAMPLING_FREQ": "100",
    "ROCPROFSYS_ROCM_DOMAINS": "marker_api",
    "ROCPROFSYS_GPU_PERF_COUNTERS": "SQ_WAVES",
}
CONFLICT = re.compile(
    r"profiler attached|inaccurate|could not be locked|failed to (un)?lock|another (process|session|profiler)"
    r"|conflict",
    re.I,
)
PL_WARN = re.compile(r"power_dpm_force_performance_level(=| for Agent)|Setting GPU performance level for PMC")
# rocprofiler-sdk's warning when KFD refuses its device lock for lack of CAP_PERFMON (counters/ioctl.cpp)
PERM_WARN = re.compile(r"could not be locked for profiling due to lack of permissions")
CAP_SYS_ADMIN, CAP_PERFMON = 21, 38
LIMIT_S = 900
SUDO = [] if os.geteuid() == 0 else ["sudo", "-n"]


class Runner:
    def __init__(self, a):
        self.a = a
        self.d = Path(a.dir)

    def session(self, name, barrier, hold):
        env = [
            f"PATH={os.environ.get('PATH', '')}",
            f"LD_LIBRARY_PATH={os.environ.get('LD_LIBRARY_PATH', '')}",
            f"ROCR_VISIBLE_DEVICES={self.a.gpu}",
            "HSA_DISABLE_COREDUMP_ON_EXCEPTION=1",
        ]
        if os.environ.get("DEBUG_CLR_AQL_DEV_QUEUE"):
            env.append(f"DEBUG_CLR_AQL_DEV_QUEUE={os.environ['DEBUG_CLR_AQL_DEV_QUEUE']}")
        env += [f"{k}={v}" for k, v in SYSENV.items()] + [f"ROCPROFSYS_OUTPUT_PATH={self.d / name}"]
        cmd = [*SUDO, "env", *env, self.a.sys_run, "--", self.a.bin, "a", "0", "1", str(barrier), str(hold)]
        with open(self.d / f"{name}.log", "w") as log:
            return track(procs.spawn_group(cmd, stdout=log, stderr=subprocess.STDOUT))

    def user(self, out, mode, n, pmc):
        cmd = [self.a.bin, mode, str(n), "20000"]
        if pmc:
            cmd = [
                self.a.rocprofv3,
                "--pmc",
                "SQ_WAVES",
                "--output-format",
                "csv",
                "-o",
                "run",
                "-d",
                str(self.d / out),
                "--",
                *cmd,
            ]
        env = dict(os.environ, ROCR_VISIBLE_DEVICES=self.a.gpu)
        with open(self.d / f"{out}.log", "w") as log:
            return track(procs.spawn_group(cmd, stdout=log, stderr=subprocess.STDOUT, env=env))


TREES: dict[int, procs.ProcessTree] = {}


def track(p: subprocess.Popen) -> subprocess.Popen:
    """Remember p's process tree (its session and descendants) so a kill reaches every process of the run."""
    TREES[p.pid] = procs.ProcessTree(p.pid)
    TREES[p.pid].refresh()
    return p


def ready(log):
    for _ in range(600):
        try:
            if re.search(r"^READY", Path(log).read_text(errors="replace"), re.M):
                return True
        except OSError:
            pass
        time.sleep(0.1)
    return False


def kill_group(p, grace: float = 5.0):
    """Stop every process of p's run: SIGTERM (sudo relays it to the command), then SIGKILL to the run's process tree
    (its session, descendants of its members, also those sudo started in a session of their own), as root for root
    processes. The root rocprof-sys-run and its pmc_fixed, or rocprofv3 and its application, must not stay on the GPU
    into the next order."""
    tree = TREES.get(p.pid) or procs.ProcessTree(p.pid)
    tree.refresh()
    tree.kill(signal.SIGTERM)
    end = time.monotonic() + grace
    while time.monotonic() < end and (tree.refresh() and tree.live()):
        time.sleep(0.2)
    tree.refresh()
    tree.kill(signal.SIGKILL)


def wait(p):
    tree = TREES.get(p.pid)
    end = time.monotonic() + LIMIT_S
    while True:  # refresh the tree while the run lives, so processes that leave its session stay known
        if tree is not None:
            tree.refresh()
        try:
            return p.wait(timeout=min(5.0, max(0.0, end - time.monotonic())))
        except subprocess.TimeoutExpired:
            if time.monotonic() >= end:
                break
    kill_group(p)
    p.wait()
    return 124


def total(tools, d):
    r = subprocess.run(
        [sys.executable, f"{tools}/sum_device_counter.py", str(d), "SQ_WAVES"],
        capture_output=True,
        text=True,
    )
    m = re.findall(r"total=(-?[0-9]+)", r.stdout)
    return int(m[-1]) if m else None


def exact(d, w):
    """SQ_WAVES rows of the fixed kernel that read exactly w waves."""
    n = 0
    for f in glob.glob(f"{d}/**/*counter_collection.csv", recursive=True):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                if (
                    r.get("Counter_Name") == "SQ_WAVES"
                    and "fixed_waves" in r.get("Kernel_Name", "")
                    and float(r["Counter_Value"]) == float(w)
                ):
                    n += 1
    return n


def loud(log):
    try:
        return int(bool(CONFLICT.search(Path(log).read_text(errors="replace"))))
    except OSError:
        return 0


def warning(d):
    """(file, line number, level, text) of the first SDK performance-level warning in the order's consoles."""
    for f in sorted(d.glob("*.log")):
        for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
            if PL_WARN.search(line):
                lv = re.search(r"power_dpm_force_performance_level='([^']*)'", line)
                return [f.name, i, lv.group(1) if lv else "unknown", line[:400]]
    return None


def first_line(d, rx):
    """(file, line number, text) of the first line matching rx in the order's consoles, or None."""
    for f in sorted(d.glob("*.log")):
        for i, line in enumerate(f.read_text(errors="replace").splitlines(), 1):
            if rx.search(line):
                return [f.name, i, line[:400]]
    return None


def session_caps():
    """Effective capabilities of a process started as the device session is (sudo -n): {perfmon, sys_admin}, or None
    when they cannot be read. KFD locks a device for counting only with CAP_PERFMON or CAP_SYS_ADMIN."""
    try:
        r = subprocess.run([*SUDO, "cat", "/proc/self/status"], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"^CapEff:\s*([0-9a-fA-F]+)", r.stdout, re.M)
    if r.returncode or not m:
        return None
    v = int(m.group(1), 16)
    return {"perfmon": bool(v >> CAP_PERFMON & 1), "sys_admin": bool(v >> CAP_SYS_ADMIN & 1)}


def not_started(res, *ps):
    """A session printed no READY: stop the order's processes and report it (the case cannot judge this order)."""
    res["session_started"] = False
    for p in ps:
        kill_group(p)
        p.wait()
    return res


def run_order(a):  # noqa: C901 - the orders in sequence
    d = Path(a.dir)
    subprocess.run(["rm", "-rf", str(d)])
    d.mkdir(parents=True)
    x = Runner(a)
    res = {"order": a.order, "session_started": True}
    bar = d / "bar"
    if a.order == "pmc_first":
        pu = x.user("user", "b", 40000, True)
        time.sleep(10)
        pd = x.session("sys", bar, 10)
        if not ready(d / "sys.log"):
            return not_started(res, pd, pu)
        bar.touch()
        res["ru"], res["rd"] = wait(pu), wait(pd)
    elif a.order == "two_sessions":
        pd = x.session("sys", d / "bar1", 70)
        if not ready(d / "sys.log"):
            return not_started(res, pd)
        (d / "bar1").touch()
        time.sleep(3)
        pd2 = x.session("sys2", d / "bar2", 55)
        if not ready(d / "sys2.log"):
            return not_started(res, pd2, pd)
        (d / "bar2").touch()
        time.sleep(3)
        res["ru"] = wait(x.user("user", "b", 4000, False))
        res["rd2"] = wait(pd2)
        res["rd"] = wait(pd)
    else:
        pd = x.session("sys", bar, 60)
        if not ready(d / "sys.log"):
            return not_started(res, pd)
        bar.touch()
        time.sleep(3)
        pmc = a.order.startswith("pmc")
        pu = x.user("user", "b", 4000, pmc)
        if a.order.endswith("2"):
            res["ru2"] = wait(x.user("user2", "a", 4000, pmc))
        res["ru"], res["rd"] = wait(pu), wait(pd)
    subprocess.run([*SUDO, "chown", "-R", f"{os.getuid()}:{os.getgid()}", str(d)], capture_output=True)
    res["total"] = total(a.tools, d / "sys")
    if a.order == "two_sessions":
        res["total2"] = total(a.tools, d / "sys2")
        res["loud_sys2"] = loud(d / "sys2.log")
    if a.order.startswith("pmc"):
        res["exact"], res["loud_user"] = exact(d / "user", a.waves), loud(d / "user.log")
        res["loud_sys"] = loud(d / "sys.log")
        if a.order == "pmc2":
            res["exact2"], res["loud_user2"] = exact(d / "user2", a.waves), loud(d / "user2.log")
    res["warning"] = warning(d)
    if a.order in ("plain1", "plain2"):
        res["session_caps"], res["perm_warning"] = session_caps(), first_line(d, PERM_WARN)
    for pat, size in (("*.db", 20 << 20), ("*.csv", 5 << 20)):
        for f in d.rglob(pat):
            if f.stat().st_size > size:
                f.unlink()
    return res


def main(argv):
    ap = argparse.ArgumentParser()
    for k in ("--order", "--dir", "--gpu", "--bin", "--rocprofv3", "--tools", "--sys-run"):
        ap.add_argument(k, required=True)
    ap.add_argument("--waves", type=int, required=True)
    a = ap.parse_args(argv)
    sys.stdout.write("\nPROFILER_NODE_RESULT " + json.dumps(run_order(a), sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

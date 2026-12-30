# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fork-without-exec children that exit normally, under each collection mode (node side). Spec: allow_risky, python.

Commands: a shell command substitution (bash -c 'x=$(echo hi | cat); echo got $x') and a Python os.fork() child that
returns through sys.exit; each under rocprofv3 --kernel-trace, --sys-trace and --pmc SQ_WAVES with a 60 s deadline (the
whole process group is killed then). Kernel-log lines "cannot create duplicate filename .../kfd/proc/<pid>" are counted
per command when the kernel log is readable: dup for pids of the command's own processes (its session, sampled while it
runs), dup_other for any other pid (another job on the node; not attributable in a container's pid namespace, where the
kernel names host pids). The shell step under --sys-trace is skipped on kernels where a duplicate KFD process
registration can crash the KFD release worker (Linux 6.17 and later, except Ubuntu 7.0.0 builds 43 and later, which
carry the crash fix) unless allow_risky. Result per step: exit code, seconds, lines of the expected output,
duplicate-registration lines (or not_checked / skipped).
"""

from __future__ import annotations

import os
import platform
import re
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

FORK_CHILD = "import os, sys\npid = os.fork()\nif pid == 0:\n    sys.exit(0)\nos.waitpid(pid, 0)\nprint('got child')\n"
DUP = "cannot create duplicate filename '/devices/virtual/kfd/kfd/proc/"
DUP_PID = re.compile(re.escape(DUP) + r"(\d+)")


def session_pids(sid: int) -> set:
    """Processes of session sid (the command and every process it started, also those that left its tree)."""
    out = set()
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as fh:
                fields = fh.read().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if len(fields) > 3 and fields[3] == str(sid):
            out.add(int(d))
    return out


def run_tracked(cmd, log_path, timeout: float):
    """n.run() that also returns every pid the command's session had while it ran (sampled every few ms)."""
    p = n.start(cmd, log_path)
    pids, done = {p.pid}, threading.Event()

    def sample():
        while not done.is_set():
            pids.update(session_pids(p.pid))
            done.wait(0.002)

    t = threading.Thread(target=sample, daemon=True)
    t.start()
    try:
        return n.wait(p, timeout), pids
    finally:
        done.set()
        t.join()


def split_dup(lines, own) -> tuple:
    """(duplicate-registration lines naming one of own pids, the others)."""
    mine = other = 0
    for x in lines:
        m = DUP_PID.search(x)
        if m:
            if int(m.group(1)) in own:
                mine += 1
            else:
                other += 1
    return mine, other


def kernel_ge(major: int, minor: int) -> bool:
    m = re.match(r"(\d+)\.(\d+)", platform.release())
    return bool(m) and (int(m.group(1)), int(m.group(2))) >= (major, minor)


def dup_crash_risk() -> bool:
    """A duplicate KFD process registration can crash the KFD release worker here (Linux 6.17+ without the fix)."""
    if not kernel_ge(6, 17):
        return False
    m = re.match(r"7\.0\.0-(\d+)-", platform.release())
    return not (m and int(m.group(1)) >= 43 and "Ubuntu" in platform.version())


def main() -> None:
    s = n.spec()
    w = s["work"]
    with open(f"{w}/fork_child.py", "w") as fh:
        fh.write(FORK_CHILD)
    kl = n.klog_readable()
    pidns = n.in_child_pidns()
    risky = dup_crash_risk() and not s.get("allow_risky")
    cmds = {
        "shell": (["bash", "-c", "x=$(echo hi | cat); echo got $x"], "got hi"),
        "python": ([s.get("python") or "python3", f"{w}/fork_child.py"], "got child"),
    }
    opts = {"kernel": ["--kernel-trace"], "sys": ["--sys-trace"], "pmc": ["--pmc", "SQ_WAVES"]}
    out = {"klog": kl, "kernel": platform.release(), "child_pidns": pidns, "steps": {}}
    for app, (cmd, want) in cmds.items():
        for m, o in opts.items():
            key = f"{app}_{m}"
            if app == "shell" and m == "sys" and risky:
                out["steps"][key] = {"skipped": "risky"}
                n.log(f"{key}: skipped (kernel {platform.release()} may crash the KFD release worker)")
                continue
            d = f"{w}/t_{key}"
            n.drop(d)
            mark = n.kmark() if kl else 0.0
            t0 = time.monotonic()
            rc, own = run_tracked([s["rocprofv3"], *o, "-d", d, "-o", "run", "--", *cmd], f"{w}/{key}.log", 60)
            wall = round(time.monotonic() - t0)
            ok = len(re.findall(rf"^{re.escape(want)}", n.read(f"{w}/{key}.log"), re.M))
            dup = dup_other = None
            if kl:
                time.sleep(1)
                dup, dup_other = split_dup(n.ksince(mark), set() if pidns else own)
            out["steps"][key] = {"rc": rc, "wall": wall, "output": ok, "dup": dup, "dup_other": dup_other}
            n.log(
                f"{key}: rc={rc} wall_s={wall} output={ok} kfd_duplicate_registrations={dup} "
                f"other_processes={dup_other} pids_seen={len(own)}"
            )
            n.drop(d)
    n.emit(out)


if __name__ == "__main__":
    main()

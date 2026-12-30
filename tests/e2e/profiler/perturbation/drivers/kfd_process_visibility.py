# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Is a running GPU program visible to the tools that list GPU processes? (node side) Spec: bin (gpu_visibility),
allow_risky, runs (3), hold_s (8).

gpu_visibility forks; the child starts THREADS idle threads, opens /dev/kfd and execs the program, which opens /dev/kfd
at once, adds 1 to 1M integers on the GPU, checks every value and holds its GPU buffer for HOLD_S seconds. While it
holds, the driver reads its /sys/class/kfd/kfd/proc/<pid> entry, `amd-smi process --json` and its open /dev/kfd files.
THREADS=16 is the race case, THREADS=0 the control. Preconditions (returned as `skip`): the host pid namespace, Linux
6.17 or later, and (unless allow_risky) a kernel where a duplicate KFD process registration cannot crash the KFD
release worker. Result per run and case: pid, exit code, wrong values, sysfs entry, amd-smi listing, duplicate-name
kernel-log lines.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n
from fork_child_exit import dup_crash_risk, kernel_ge


def smi_lists(pid: int) -> int:
    try:
        r = subprocess.run(["amd-smi", "process", "--json"], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return 0
    return len(re.findall(rf'"pid": {pid},', r.stdout))


def one(s: dict, w: str, r: int, threads: int, smi: bool, kl: bool) -> dict:
    c = "control" if threads == 0 else "race"
    lg = f"{w}/{c}_{r}.log"
    mark = n.kmark() if kl else 0.0
    hold = int(s.get("hold_s", 8))
    p = n.start([s["bin"], str(threads)], lg, env={"HOLD_S": hold})
    pid = None
    for _ in range(300):
        m = re.search(r"^READY pid=(\d+)", n.read(lg), re.M)
        if m:
            pid = int(m.group(1))
            break
        if p.poll() is not None:
            break
        time.sleep(0.1)
    if pid is None:
        return {"case": c, "rc": n.wait(p, hold + 60), "ready": False}
    res = {
        "case": c,
        "pid": pid,
        "ready": True,
        "sysfs": (n.KFD_PROC / str(pid)).exists(),
        "smi": (smi_lists(pid) > 0) if smi else None,
        "fd_scan": pid in n.kfd_fd_holders(),
    }
    res["rc"] = n.wait(p, hold + 60)
    g = n.first_line(lg, r"^GPU ")
    res["wrong"] = n.field(g, "wrong_values") or None
    if kl:
        time.sleep(1)
        res["dup"] = sum(
            1 for x in n.ksince(mark) if f"cannot create duplicate filename '/devices/virtual/kfd/kfd/proc/{pid}'" in x
        )
    n.log(f"run={r} {res}")
    return res


def main() -> None:
    s = n.spec()
    w = s["work"]
    if n.in_child_pidns():
        n.emit(
            {
                "skip": "needs the host pid namespace (run on the host or in a container sharing it): sysfs and "
                "amd-smi name processes by host pid"
            }
        )
        return
    if not kernel_ge(6, 17):
        n.emit({"skip": f"needs Linux 6.17 or later (the race cannot occur on {platform.release()})"})
        return
    if dup_crash_risk() and not s.get("allow_risky"):
        n.emit(
            {
                "skip_risky": f"kernel {platform.release()} may crash the KFD release worker after the duplicate "
                "registration"
            }
        )
        return
    smi, kl = bool(shutil.which("amd-smi")), n.klog_readable()
    out = {"kernel": platform.release(), "amd_smi": smi, "klog": kl, "runs": []}
    for r in range(1, int(s.get("runs", 3)) + 1):
        for t in (16, 0):
            out["runs"].append(one(s, w, r, t, smi, kl))
    n.emit(out)


if __name__ == "__main__":
    main()

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Device-wide counter session next to an unprofiled victim (node side). Spec: pmc_fixed, opt_app.

The GPU under test (spec gpu, a ROCR_VISIBLE_DEVICES index) must be idle: no other process with memory or a queue on it
for 30 s, else idle_wait_left; GPU processes elsewhere on the node are listed, not waited for. Three cycles; each times
the victim (`opt_app many 400000`, from start to exit by a blocking wait: no polling step) 5 times alone, then starts
a root rocprof-sys device-counter session (ROCPROFSYS_GPU_PERF_COUNTERS=SQ_WAVES, takes the KFD device lock) around
`pmc_fixed a 0 1 <barrier> <hold>`, which only holds the GPU (hold covers the 5 victim runs), and times the victim 5
times next to it. Result per cycle: the times, whether the session started, the victim's HIPFAIL line with the
session, the opt_app checks; also the session's effective capabilities (session_caps: KFD locks a device for counting
only with CAP_PERFMON or CAP_SYS_ADMIN) and the SDK's first device-lock permission warning (perm_warning).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

VICTIM_KERNELS = "400000"
CAP_PERFMON, CAP_SYS_ADMIN = 38, 21
PERM_WARN = r"could not be locked for profiling due to lack of permissions"
SYSENV = {
    "ROCPROFSYS_TRACE": "0",
    "ROCPROFSYS_PROFILE": "0",
    "ROCPROFSYS_USE_SAMPLING": "0",
    "ROCPROFSYS_USE_ROCPD": "1",
    "ROCPROFSYS_USE_PROCESS_SAMPLING": "1",
    "ROCPROFSYS_PROCESS_SAMPLING_FREQ": "100",
    "ROCPROFSYS_GPU_PERF_COUNTERS": "SQ_WAVES",
}


def victim(s: dict, log_path: str, limit: float = 600.0) -> float:
    """Seconds from start to exit: a blocking wait, so the time is not rounded to a polling step."""
    t0 = time.monotonic()
    p = n.start([s["opt_app"], "many", VICTIM_KERNELS], log_path, append=True)
    timer = threading.Timer(limit, n.wait, (p, 0.1))
    timer.start()
    p.wait()
    took = time.monotonic() - t0
    timer.cancel()
    n.wait(p, 5)
    return round(took, 4)


def session_caps():
    """Effective capabilities of a process started as the session is (as_root): {perfmon, sys_admin}, or None."""
    cmd, env = n.as_root(["cat", "/proc/self/status"])
    try:
        r = subprocess.run(cmd, env=n.env_with(env), capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"^CapEff:\s*([0-9a-fA-F]+)", r.stdout, re.M)
    if r.returncode or not m:
        return None
    v = int(m.group(1), 16)
    return {"perfmon": bool(v >> CAP_PERFMON & 1), "sys_admin": bool(v >> CAP_SYS_ADMIN & 1)}


def main() -> None:
    s = n.spec()
    w = s["work"]
    g = s.get("gpu", "0")
    out = {"idle_wait_left": n.wait_idle_gpu(g, 30), "cycles": [], "opt_app": [], "session_caps": session_caps()}
    out["other_gpu_processes_on_the_node"] = [
        p for p in n.kfd_sysfs_pids() if p != os.getpid() and p not in out["idle_wait_left"]
    ]
    if out["idle_wait_left"]:
        n.emit(out)
        return
    for c in (1, 2, 3):
        a = [victim(s, f"{w}/victim_alone.log") for _ in range(5)]
        out["opt_app"].append(n.opt_app_check(f"{w}/victim_alone.log", "victim_alone"))
        bar = f"{w}/bar{c}"
        n.drop(bar)
        hold = str(int(15 + 3 + 5 * 2 * max(a)))
        cmd, env = n.as_root(
            ["rocprof-sys-run", "--", s["pmc_fixed"], "a", "0", "1", bar, hold],
            {**SYSENV, "ROCPROFSYS_OUTPUT_PATH": f"{w}/sys{c}"},
        )
        d = n.start(cmd, f"{w}/daemon{c}.log", env=env)
        if not n.wait_for(f"{w}/daemon{c}.log", r"READY", 30, d):
            n.wait(d, 5)
            out["cycles"].append({"session_started": False})
            break
        open(bar, "w").close()
        time.sleep(3)
        b = [victim(s, f"{w}/victim_with_session.log") for _ in range(5)]
        n.wait(d, 300 + int(hold))
        n.chown_back(f"{w}/sys{c}")
        cy = {"session_started": True, "alone": a, "with": b, "hipfail": n.hipfail(f"{w}/victim_with_session.log")}
        warn = n.first_line(f"{w}/daemon{c}.log", PERM_WARN)
        if warn and "perm_warning" not in out:
            out["perm_warning"] = [f"daemon{c}.log", warn.strip()[:300]]
        out["cycles"].append(cy)
        n.log(f"cycle {c}: {cy}")
        n.drop(f"{w}/sys{c}")
        if cy["hipfail"]:
            break
    n.emit(out)


if __name__ == "__main__":
    main()

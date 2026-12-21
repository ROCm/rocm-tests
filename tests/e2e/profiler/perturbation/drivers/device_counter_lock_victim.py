# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Device-wide counter session next to an unprofiled victim (node side). Spec: pmc_fixed, opt_app, gpu, tools.

The GPU under test (spec gpu, a ROCR_VISIBLE_DEVICES index) must be idle: no other process with memory or a queue on it
for 30 s, else idle_wait_left; GPU processes elsewhere on the node are listed, not waited for. One warm-up victim run
(not judged), then three cycles; each runs 5 pairs of victim runs (`opt_app many 400000`, timed from start to exit by
a blocking wait: no polling step), one alone and one next to a root rocprof-sys device-counter session
(ROCPROFSYS_GPU_PERF_COUNTERS=SQ_WAVES, takes the KFD device lock) around `pmc_fixed a 0 1 <barrier> <hold>`, which
only holds the GPU for that one run; the order inside the pairs alternates (alone first, then with first), so the
node's drift falls on both sides. Result per cycle: the times, the victim's exit codes alone and with a session,
whether every session started, their exit codes (console tail of a failed one) and SQ_WAVES totals
(sum_device_counter.py from spec tools: the positive control that each counted; session_total = the smallest), the
victim's HIPFAIL line with a session, the opt_app checks; also the session's effective capabilities
(session_caps: KFD locks a device for counting only with CAP_PERFMON or CAP_SYS_ADMIN) and the SDK's first device-lock
permission warning (perm_warning).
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


def victim(s: dict, log_path: str, rcs: list | None = None, limit: float = 600.0) -> float:
    """Seconds from start to exit: a blocking wait, so the time is not rounded to a polling step. The exit code is
    appended to rcs (124 when killed at the limit)."""
    t0 = time.monotonic()
    p = n.start([s["opt_app"], "many", VICTIM_KERNELS], log_path, append=True)
    killed = threading.Event()

    def stop() -> None:
        killed.set()
        n.wait(p, 0.1)

    timer = threading.Timer(limit, stop)
    timer.start()
    rc = p.wait()
    took = time.monotonic() - t0
    timer.cancel()
    n.wait(p, 5)
    if rcs is not None:
        rcs.append(124 if killed.is_set() else n.procs.shell_rc(rc))
    return round(took, 4)


def daemon_total(tools: str, d: str):
    """The session's SQ_WAVES total (sum_device_counter.py), None without counter data."""
    try:
        r = subprocess.run(
            [sys.executable, f"{tools}/sum_device_counter.py", d, "SQ_WAVES"],
            capture_output=True,
            text=True,
            timeout=600,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.findall(r"total=(-?[0-9]+)", r.stdout)
    return int(m[-1]) if m else None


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


PAIRS = 5


def session_run(s: dict, w: str, tag: str, longest: float, times: list, rcs: list):
    """One device-counter session around one victim run: (started, session exit code, SQ_WAVES total, console tail);
    the victim's time and exit code are appended to times and rcs."""
    bar = f"{w}/bar{tag}"
    n.drop(bar)
    hold = str(int(15 + 3 + 2 * longest))
    cmd, env = n.as_root(
        ["rocprof-sys-run", "--", s["pmc_fixed"], "a", "0", "1", bar, hold],
        {**SYSENV, "ROCPROFSYS_OUTPUT_PATH": f"{w}/sys{tag}"},
    )
    log = f"{w}/daemon{tag}.log"
    d = n.start(cmd, log, env=env)
    if not n.wait_for(log, r"READY", 30, d):
        return False, n.wait(d, 5), None, n.read(log)[-2000:]
    open(bar, "w").close()
    time.sleep(3)
    times.append(victim(s, f"{w}/victim_with_session.log", rcs))
    drc = n.wait(d, 300 + int(hold))
    n.chown_back(f"{w}/sys{tag}")
    total = daemon_total(s.get("tools", ""), f"{w}/sys{tag}") if s.get("tools") else None
    n.drop(f"{w}/sys{tag}")
    return True, drc, total, n.read(log)[-2000:] if drc != 0 else ""


def note_perm_warning(out: dict, w: str, tag: str) -> None:
    """The first session log with the SDK's device-lock permission warning, as perm_warning [log, line]."""
    warn = n.first_line(f"{w}/daemon{tag}.log", PERM_WARN)
    if warn and "perm_warning" not in out:
        out["perm_warning"] = [f"daemon{tag}.log", warn.strip()[:300]]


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
    est = victim(s, f"{w}/victim_warmup.log")  # sizes the hold of the first session; not judged
    for c in (1, 2, 3):
        rc_alone: list = []
        rc_with: list = []
        a: list = []
        b: list = []
        drcs: list = []
        totals: list = []
        tails: list = []
        started = True
        for i in range(PAIRS):
            # alone and with alternate inside the cycle (ABBA over the pairs), so drift falls on both sides
            for kind in ("alone", "with") if (i + c) % 2 == 0 else ("with", "alone"):
                if kind == "alone":
                    a.append(victim(s, f"{w}/victim_alone.log", rc_alone))
                    continue
                ok, drc, total, tail = session_run(s, w, f"{c}_{i}", max([est, *a]), b, rc_with)
                note_perm_warning(out, w, f"{c}_{i}")
                if not ok:
                    out["cycles"].append({"session_started": False, "daemon_rc": drc, "daemon_tail": tail})
                    started = False
                    break
                drcs.append(drc)
                totals.append(total)
                if drc != 0:
                    tails.append(tail)
            if not started:
                break
            n.log(f"cycle {c} pair {i + 1}: alone={a[-1:]} with={b[-1:]}")
        if not started:
            break
        out["opt_app"].append(n.opt_app_check(f"{w}/victim_alone.log", "victim_alone"))
        cy = {
            "session_started": True,
            "alone": a,
            "alone_after": [],
            "with": b,
            "order": "alone/with alternating in pairs, one session per with run",
            "hipfail": n.hipfail(f"{w}/victim_with_session.log"),
            "rc_alone": rc_alone,
            "rc_with": rc_with,
            "daemon_rc": next((x for x in drcs if x != 0), 0),
            "daemon_rcs": drcs,
            "session_totals": totals,
            "session_total": min(totals) if totals and None not in totals else None,
        }
        if tails:
            cy["daemon_tail"] = tails[0]
        out["cycles"].append(cy)
        n.log(f"cycle {c}: {cy}")
        if cy["hipfail"]:
            break
    n.emit(out)


if __name__ == "__main__":
    main()

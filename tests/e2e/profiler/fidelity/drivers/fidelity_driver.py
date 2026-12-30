# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Node-side process orchestration of the fidelity cases. Each subcommand prints one PROFILER_NODE_RESULT JSON line.

fidelity_driver.py iv --seconds S --log L -- CMD...
    Counts amdgpu_iv tracepoint hits per (client, source) with bpftrace (root or sudo -n) for S seconds around CMD
    (started once bpftrace attached; CMD limited to 120 s). Result: ready, counts {"client,source": n}, rc, output,
    window_s (S), cmd_wall_s (CMD's run time) and cmd_end_s (seconds from bpftrace's READY to CMD's end: above window_s
    the count missed the end of CMD).
fidelity_driver.py fault --seconds S --go G --log L -- CMD...
    Starts CMD (with HSA_XNACK=1 in its environment) gated on file G, so its pid is known before the probe: counts
    kfd_smi_event_page_fault_start calls of that process with bpftrace when root or sudo -n and bpftrace exist, then
    releases the gate and waits up to 300 s for CMD. Result: probe (attached / why not), ref, rc, output.
fidelity_driver.py churn --neighbour-log NL --log L [--neighbour] -- CMD... -- NEIGHBOUR...
    Runs CMD (limit 900 s); with --neighbour, NEIGHBOUR is started again 100 ms after each exit until CMD ends, each
    run in its own session and killed with its group after NEIGHBOUR_LIMIT_S (60 s). Result: rc, output,
    neighbour_runs, neighbour_failed (non-zero exits), neighbour_timeouts, neighbour_output (last part).
fidelity_driver.py parallel --log-prefix P --gpus 0,1,.. [--timeout T] -- CMD...
    Runs CMD once per GPU at the same time (ROCR_VISIBLE_DEVICES=<gpu> each, each in its own session); a process still
    running after T seconds (default 1200) is killed with its group (rc 124). Result: wall_s, rcs, outputs.
  fidelity_driver.py maxrss --timeout T --log L [--unset VAR]... [--stall S --watch PATH]... [--need-gb G] -- CMD...
      Runs CMD in its own process group and reports the maximum resident set size of it and its waited-for
      descendants (wait4), as /usr/bin/time %M does. With --need-gb, CMD is not started when the filesystem of the
      working directory has less than G GB free (result not_run "disk", need_gb, free_gb, disk_path). With --stall,
      the group is killed when neither L nor any file under the --watch paths changed for S seconds (killed "stall",
      the thread stacks of its live processes recorded first, node_helper stacks.record); after T seconds it is killed
      in any case (killed "timeout"). Result: rc, maxrss_kb, wall_s, killed, idle_s, watched_bytes, stacks (records),
      stack_files (records with frames), output.

Processes, root access and thread stacks come from the shared node_helper modules (procs, privileged, stacks).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _node_helper_path  # puts the node_helper directory on sys.path
import privileged
import procs

NODE_HELPER = _node_helper_path.HELPER

MARKER = "PROFILER_NODE_RESULT "
NEIGHBOUR_SEP = "::neighbour::"
NEIGHBOUR_LIMIT_S = 60.0
IV_BT = """tracepoint:amdgpu:amdgpu_iv { @iv[args->client_id, args->src_id] = count(); }
interval:ms:200 /@ready == 0/ { printf("READY\\n"); @ready = 1; }
interval:s:1 /@ready == 1/ { @secs = @secs + 1; if (@secs >= $1) { exit(); } }
"""
FAULT_BT = """#include <linux/sched.h>
kprobe:kfd_smi_event_page_fault_start /((struct task_struct *)arg1)->tgid == $2/ { @f = count(); }
interval:ms:200 /@r == 0/ { printf("READY\\n"); @r = 1; }
interval:s:1 /@r == 1/ { @s = @s + 1; if (@s >= $1) { exit(); } }
"""


def emit(res: dict) -> None:
    print(MARKER + json.dumps(res), flush=True)


no_core = procs.no_core


def read(path: Path, n: int = 200000) -> str:
    try:
        return path.read_text(errors="replace")[-n:]
    except OSError:
        return ""


def wait_ready(log: Path, limit_s: float) -> bool:
    end = time.monotonic() + limit_s
    while time.monotonic() < end:
        if "READY" in read(log):
            return True
        time.sleep(0.1)
    return "READY" in read(log)


def run_logged(cmd: list[str], log: Path, timeout: float, env: dict | None = None) -> int:
    with open(log, "w") as fh:
        p = procs.spawn_group(cmd, stdout=fh, stderr=subprocess.STDOUT, preexec_fn=no_core, env=env)
        try:
            return p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            procs.kill_group(p.pid)
            p.wait()
            return 124


def bpftrace_start(script: str, args: list[str], out: Path) -> tuple[subprocess.Popen | None, str]:
    bt = shutil.which("bpftrace")
    if not privileged.root_access():
        return None, f"no root access ({privileged.no_root_reason()})"
    if not bt:
        return None, "bpftrace not found"
    f = out.with_suffix(".bt")
    f.write_text(script)
    fh = open(out, "w")  # noqa: SIM115 - kept open for bpftrace's lifetime
    return subprocess.Popen(privileged.as_root([bt, str(f), *args]), stdout=fh, stderr=subprocess.STDOUT), ""


def cmd_iv(a) -> dict:
    log, bt_out = Path(a.log), Path(a.log + ".bt.txt")
    bt, why = bpftrace_start(IV_BT, [str(a.seconds)], bt_out)
    if bt is None:
        return {"ready": False, "why": why}
    if not wait_ready(bt_out, 40):
        bt.kill()
        return {"ready": False, "why": " ".join(read(bt_out)[:120].split())}
    t_ready = time.monotonic()
    rc = run_logged(a.cmd, log, 120)
    t_end = time.monotonic()
    bt.wait()
    counts = {f"{c},{s}": int(n) for c, s, n in re.findall(r"^@iv\[(\d+), (\d+)\]: (\d+)", read(bt_out), re.M)}
    return {
        "ready": True,
        "rc": rc,
        "counts": counts,
        "output": read(log),
        "window_s": a.seconds,
        "cmd_wall_s": round(t_end - t_ready, 3),
        "cmd_end_s": round(t_end - t_ready, 3),
    }


def cmd_fault(a) -> dict:
    log, bt_out, go = Path(a.log), Path(a.log + ".bt.txt"), Path(a.go)
    go.unlink(missing_ok=True)
    env = {**os.environ, "HSA_XNACK": "1"}
    fh = open(log, "w")  # noqa: SIM115 - kept open for the application's lifetime
    gate = 'while [ ! -e "$0" ]; do sleep 0.1; done; exec "$@"'
    p = procs.spawn_group(
        ["sh", "-c", gate, str(go), *a.cmd], stdout=fh, stderr=subprocess.STDOUT, env=env, preexec_fn=no_core
    )
    bt, why = bpftrace_start(FAULT_BT, [str(a.seconds), str(p.pid)], bt_out)
    if bt is not None and not wait_ready(bt_out, 60):
        why = "bpftrace did not attach: " + " ".join(read(bt_out)[:200].split())
        bt.kill()
        bt = None
    go.touch()
    for _ in range(300):
        if p.poll() is not None:
            break
        time.sleep(1)
    if p.poll() is None:
        procs.kill_group(p.pid)
    rc = p.wait()
    ref = None
    if bt is not None:
        bt.wait()
        m = re.search(r"^@f: (\d+)", read(bt_out), re.M)
        ref = int(m.group(1)) if m else 0
    return {"pid": p.pid, "probe": "attached" if bt is not None else why, "ref": ref, "rc": rc, "output": read(log)}


def cmd_churn(a) -> dict:
    main, nb = a.cmd, a.neighbour_cmd
    stop = threading.Event()
    runs, failed, timeouts = [0], [0], [0]
    nlog = Path(a.neighbour_log)

    def neighbour() -> None:
        with open(nlog, "a") as fh:
            while not stop.is_set():
                p = procs.spawn_group(nb, stdout=fh, stderr=subprocess.STDOUT, preexec_fn=no_core)
                try:
                    rc = p.wait(timeout=NEIGHBOUR_LIMIT_S)
                except subprocess.TimeoutExpired:
                    procs.kill_group(p.pid)
                    p.wait()
                    rc = 124
                    timeouts[0] += 1
                procs.kill_group(p.pid)  # what the run left behind in its group
                runs[0] += 1
                failed[0] += int(rc != 0)
                time.sleep(0.1)

    t = threading.Thread(target=neighbour) if a.neighbour else None
    if t:
        t.start()
    rc = run_logged(main, Path(a.log), 900)
    stop.set()
    if t:
        t.join()
    return {
        "rc": rc,
        "output": read(Path(a.log)),
        "neighbour_runs": runs[0],
        "neighbour_failed": failed[0],
        "neighbour_timeouts": timeouts[0],
        "neighbour_output": read(nlog, 20000),
    }


def cmd_parallel(a) -> dict:
    gpus = [g for g in a.gpus.split(",") if g]
    t0 = time.monotonic()
    started = []
    for g in gpus:
        env = {**os.environ, "ROCR_VISIBLE_DEVICES": g}
        fh = open(f"{a.log_prefix}_{g}.log", "w")  # noqa: SIM115 - closed after wait
        cmd = [x.replace("{gpu}", g) for x in a.cmd]
        started.append(
            (g, fh, procs.spawn_group(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, preexec_fn=no_core))
        )
    rcs = {}
    for g, fh, p in started:
        try:
            rcs[g] = procs.shell_rc(p.wait(timeout=max(1.0, a.timeout - (time.monotonic() - t0))))
        except subprocess.TimeoutExpired:
            procs.kill_group(p.pid)
            p.wait()
            rcs[g] = 124
        procs.kill_group(p.pid)  # what the run left behind in its group
        fh.close()
    wall = round(time.monotonic() - t0, 3)
    return {"wall_s": wall, "rcs": rcs, "outputs": {g: read(Path(f"{a.log_prefix}_{g}.log"), 4000) for g in gpus}}


def free_gb(path: str) -> float:
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 2**30


def tree_state(paths: list[str]) -> tuple[int, int]:
    """(bytes, files) under each path (a file or a directory; missing paths count nothing)."""
    size = files = 0
    for top in paths:
        walk = [(os.path.dirname(top), [], [os.path.basename(top)])] if os.path.isfile(top) else list(os.walk(top))
        for d, _, names in walk:
            for n in names:
                try:
                    size += os.lstat(os.path.join(d, n)).st_size
                    files += 1
                except OSError:
                    pass
    return size, files


def cmd_maxrss(a) -> dict:
    disk_path = os.getcwd()
    if a.need_gb:
        free = free_gb(disk_path)
        if free < a.need_gb:
            return {"not_run": "disk", "need_gb": a.need_gb, "free_gb": round(free, 1), "disk_path": disk_path}
    env = dict(os.environ)
    for k in a.unset or []:
        env.pop(k, None)
    log = Path(a.log)
    t0 = time.monotonic()
    killed, last, changed, recs = None, None, t0, []
    with open(log, "w") as fh:
        p = procs.spawn_group(a.cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, preexec_fn=no_core)
        tree = procs.ProcessTree(p.pid)
        while True:
            pid, status, ru = os.wait4(p.pid, os.WNOHANG)
            if pid:
                break
            now = time.monotonic()
            tree.refresh()
            if a.stall:
                state = (log.stat().st_size if log.exists() else 0, tree_state(a.watch or []))
                if state != last:
                    last, changed = state, now
                elif now - changed >= a.stall:
                    killed = "stall"
            if killed is None and now - t0 >= a.timeout:
                killed = "timeout"
            if killed:
                if killed == "stall":
                    recs = procs.thread_stacks(p.pid, tree, str(log.with_suffix("")))
                tree.refresh()
                tree.kill()
                _, status, ru = os.wait4(p.pid, 0)
                break
            time.sleep(a.poll)
    p.returncode = os.waitstatus_to_exitcode(status)  # reaped here; keeps Popen from waiting again
    tree.refresh()
    tree.kill()
    return {
        "rc": os.waitstatus_to_exitcode(status),
        "maxrss_kb": ru.ru_maxrss,
        "wall_s": round(time.monotonic() - t0, 3),
        "killed": killed,
        "idle_s": round(time.monotonic() - changed, 1) if killed else 0.0,
        "watched_bytes": last[1][0] if last else None,
        "stacks": recs,
        "stack_files": sum(1 for r in recs if r.get("frames") and not r.get("note")),
        "output": read(log),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    s = sub.add_parser("iv")
    s.add_argument("--seconds", type=int, required=True)
    s.add_argument("--log", required=True)
    s.add_argument("cmd", nargs=argparse.REMAINDER)
    s = sub.add_parser("fault")
    s.add_argument("--seconds", type=int, required=True)
    s.add_argument("--go", required=True)
    s.add_argument("--log", required=True)
    s.add_argument("cmd", nargs=argparse.REMAINDER)
    s = sub.add_parser("churn")
    s.add_argument("--log", required=True)
    s.add_argument("--neighbour-log", required=True)
    s.add_argument("--neighbour", action="store_true")
    s.add_argument("cmd", nargs=argparse.REMAINDER)
    s = sub.add_parser("parallel")
    s.add_argument("--log-prefix", required=True)
    s.add_argument("--gpus", required=True)
    s.add_argument("--timeout", type=float, default=1200.0)
    s.add_argument("cmd", nargs=argparse.REMAINDER)
    s = sub.add_parser("maxrss")
    s.add_argument("--timeout", type=float, required=True)
    s.add_argument("--log", required=True)
    s.add_argument("--unset", action="append")
    s.add_argument("--stall", type=float, default=0.0, help="kill after this many seconds without progress")
    s.add_argument("--watch", action="append", help="file or directory whose growth counts as progress")
    s.add_argument("--need-gb", type=float, default=0.0, help="free GB needed in the working directory's filesystem")
    s.add_argument("--poll", type=float, default=1.0, help=argparse.SUPPRESS)
    s.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if a.step == "churn":
        i = cmd.index(NEIGHBOUR_SEP)
        cmd, a.neighbour_cmd = cmd[:i], cmd[i + 1 :]
    a.cmd = cmd
    steps = {"iv": cmd_iv, "fault": cmd_fault, "churn": cmd_churn, "parallel": cmd_parallel, "maxrss": cmd_maxrss}
    emit(steps[a.step](a))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Node-side steps of the PC-sampling interval case that need a background profiled process.

  pcs_kill_driver.py kill --rocprofv3 R --app OPT_APP --dir D
      Times a one-kernel opt_app start three times (the median is the baseline), runs opt_app many 4000000 under
      host-trap PC sampling at a 10 s interval in its own session, sends SIGKILL to that session after 2.5 s, then times
      the same one-kernel start once more (the stall lasts until the interval ends, so only the first start after the
      kill shows it). A sampled process still alive 60 s after the kill is reported (stuck, state, kernel stack). Each
      start is limited to START_LIMIT_S (120 s), so the step ends within about 9.5 minutes (3 starts, 2.5 s, 60 s wait,
      1 start), below the controller's 1,500 s limit: a slow start is a result (rc 124), not a lost driver.
  pcs_kill_driver.py huge --rocprofv3 R --app OPT_APP --dir D --interval US
      Runs opt_app long under host-trap PC sampling at interval US in its own session; waits up to 120 s for it to end,
      else sends SIGKILL to the session (killed: true) and waits 10 s more. A process still there then is reported as
      stuck (with its state and kernel stack) and not waited for.

Each prints one JSON line (the run's log is <dir>.log). Processes come from the shared node_helper procs module.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _node_helper_path  # puts the node_helper directory on sys.path
import procs

NODE_HELPER = _node_helper_path.HELPER

PCS = ["--pc-sampling-beta-enabled", "--pc-sampling-unit", "time", "--pc-sampling-method", "host_trap"]
START_LIMIT_S = 120.0


def timed(argv: list[str], log: Path, timeout: float = START_LIMIT_S) -> tuple[float, int, str]:
    t = time.monotonic()
    with open(log, "w") as fh:
        try:
            rc = subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout, check=False).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    return round(time.monotonic() - t, 3), rc, log.read_text(errors="replace")[-4000:]


def state(pid: int) -> str:
    """Process state letter ('' when gone)."""
    st = procs.stat(pid)
    return st.state if st else ""


alive = procs.alive


def start(argv: list[str], log: Path) -> subprocess.Popen:
    fh = open(log, "w")  # noqa: SIM115 - kept open for the child's lifetime
    return procs.spawn_group(argv, stdout=fh, stderr=subprocess.STDOUT, preexec_fn=procs.no_core)


def killpg(p: subprocess.Popen) -> None:
    procs.kill_group(p.pid)


def stuck(pid: int) -> dict:
    """What is known about a process that a SIGKILL did not end."""
    try:
        stack = " ".join(Path(f"/proc/{pid}/stack").read_text().splitlines()[:3])
    except OSError:
        stack = ""
    return {"stuck": True, "pid": pid, "state": state(pid), "stack": stack}


def cmd_kill(a) -> dict:
    d = Path(a.dir)
    before = [timed([a.app, "many", "1"], Path(f"{a.dir}_start_before{i}.log")) for i in range(3)]
    sb = round(statistics.median(x[0] for x in before), 3)
    rb = max((x[1] for x in before), key=abs)
    tb = next((x[2] for x in before if x[1] != 0), before[-1][2])
    p = start(
        [
            a.rocprofv3,
            *PCS,
            "--pc-sampling-interval",
            "10000000",
            "-f",
            "csv",
            "-d",
            str(d),
            "-o",
            "run",
            "--",
            a.app,
            "many",
            "4000000",
        ],
        Path(f"{a.dir}.log"),
    )
    time.sleep(2.5)
    killpg(p)
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        return {**stuck(p.pid), "start_before_s": sb, "start_before_rc": rb, "start_before_out": tb}
    sa, ra, ta = timed([a.app, "many", "1"], Path(f"{a.dir}_start_after.log"))
    return {
        "stuck": False,
        "start_before_s": sb,
        "start_before_all_s": [x[0] for x in before],
        "start_before_rc": rb,
        "start_before_out": tb,
        "start_after_s": sa,
        "start_after_rc": ra,
        "start_after_out": ta,
        "killed_rc": p.returncode,
    }


def cmd_huge(a) -> dict:
    d, log = Path(a.dir), Path(f"{a.dir}.log")
    t0 = time.monotonic()
    p = start(
        [
            a.rocprofv3,
            *PCS,
            "--pc-sampling-interval",
            str(a.interval),
            "-f",
            "csv",
            "-d",
            str(d),
            "-o",
            "run",
            "--",
            a.app,
            "long",
        ],
        log,
    )
    t = 0
    killed = False
    while alive(p.pid) and t < 120:
        time.sleep(1)
        t += 1
    if alive(p.pid):
        killpg(p)
        killed = True
        time.sleep(10)
    if alive(p.pid):
        return stuck(p.pid)
    rc = p.wait()
    return {
        "stuck": False,
        "rc": rc,
        "killed": killed,
        "wall_s": round(time.monotonic() - t0, 3),
        "log": log.read_text(errors="replace")[-20000:],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("kill", "huge"))
    ap.add_argument("--rocprofv3", required=True)
    ap.add_argument("--app", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--interval", type=int, default=0)
    a = ap.parse_args()
    print("PROFILER_NODE_RESULT " + json.dumps(cmd_kill(a) if a.step == "kill" else cmd_huge(a)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

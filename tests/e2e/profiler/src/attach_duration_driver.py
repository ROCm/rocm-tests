# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One timed rocprofv3 --pid --attach-duration-msec run against attach_target (node side, standard library only).

  attach_duration_driver.py --binary B --dir D --rocprofv3 R --kids K --seconds S [--pmc C ...] -- ROCPROFV3_OPTIONS

Starts attach_target (ROCP_TOOL_ATTACH=1) for S seconds with K GPU children (K > 1) or as one GPU process, waits for
its first STEP line, waits 1 s (a tree's second child starts; a single process is attached about 2.5 s after its start,
so a 4 s capture's detach output is still being written when it exits at 7 s), runs rocprofv3 --pid with the options
(rocpd output, one database per process) under a 180 s kill timeout, waits for the target and reads every GPU
process's database. Target and rocprofv3 run as root (sudo -n) unless the driver runs as root. Prints
``PROFILER_NODE_RESULT <json>`` last: verdict (ok | FAIL | no_start), prof_rc, target_rc (the exit status of the
target: the single process, or the parent of a tree; sudo passes it on), detach_success, hung, done, aborted,
lost_output, signature. A run is FAIL when the target hung or exited non-zero, rocprofv3 was killed, a GPU process
printed no DONE, an abort message, a child exited non-zero, or a GPU process's database lacks rows (``assess``).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time

ABORT = re.compile(r"^F\d{4} |Check failed|Check failure|out_of_range|terminate called|Aborted|SIGABRT|SIGSEGV|HIPFAIL")
SUDO = os.geteuid() != 0


def sudo(cmd: list[str]) -> list[str]:
    if not SUDO:
        return cmd
    keep = [
        f"{k}={os.environ[k]}"
        for k in ("PATH", "LD_LIBRARY_PATH", "ROCR_VISIBLE_DEVICES", "ROCM_PATH")
        if k in os.environ
    ]
    return ["sudo", "-n", "env", *keep, *cmd]


def count(db, view: str) -> int:
    try:
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as c:
            return c.execute(f"select count(*) from {view}").fetchone()[0]  # nosec B608 - fixed view names
    except sqlite3.Error:
        return 0


def run(a: argparse.Namespace, opts: list[str]) -> dict:
    d = Path(a.dir)
    subprocess.run(sudo(["rm", "-rf", str(d)]), check=False)
    d.mkdir(parents=True)
    kids, secs, pmc = a.kids, a.seconds, (["--pmc", *a.pmc] if a.pmc else [])
    nkids = kids if kids > 1 else 0
    with open(d / "target.log", "w") as tlog:
        env = dict(os.environ, ROCP_TOOL_ATTACH="1", HSA_DISABLE_COREDUMP_ON_EXCEPTION="1")
        tp = subprocess.Popen(
            sudo(
                [
                    "env",
                    "ROCP_TOOL_ATTACH=1",
                    "HSA_DISABLE_COREDUMP_ON_EXCEPTION=1",
                    a.binary,
                    str(secs),
                    "50",
                    str(nkids),
                ]
            ),
            cwd=d,
            env=env,
            stdout=tlog,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        child = None
        for _ in range(60):
            m = re.search(r"^STEP pid=(\d+)", (d / "target.log").read_text(errors="replace"), re.M)
            if m:
                child = int(m.group(1))
                break
            time.sleep(0.5)
        target = child
        if nkids and child is not None:
            try:
                target = int(Path(f"/proc/{child}/stat").read_text().rsplit(")", 1)[1].split()[1])  # the parent
            except (OSError, IndexError, ValueError):
                target = None
        time.sleep(1)
        if target is None:
            subprocess.run(sudo(["pkill", "-KILL", "-s", str(tp.pid)]), check=False)
            subprocess.run(sudo(["kill", "-KILL", str(tp.pid)]), check=False)
            tp.wait()
            return dict(verdict="no_start", detail="target printed no STEP line or its first GPU process ended at once")
        with open(d / "rocprofv3.log", "w") as rl:
            prc = subprocess.run(
                sudo(
                    [
                        "timeout",
                        "-s",
                        "KILL",
                        "180",
                        a.rocprofv3,
                        "--pid",
                        str(target),
                        *opts,
                        *pmc,
                        "-f",
                        "rocpd",
                        "-d",
                        str(d / "out"),
                        "-o",
                        "run_%pid%",
                    ]
                ),
                cwd=d,
                stdout=rl,
                stderr=subprocess.STDOUT,
            ).returncode
        try:
            target_rc = tp.wait(timeout=secs * 2 + 60)
            hung = False
        except subprocess.TimeoutExpired:
            hung = True
            for p in set(re.findall(r"pid=(\d+)", (d / "target.log").read_text(errors="replace"))) | {str(target)}:
                subprocess.run(sudo(["kill", "-KILL", p]), check=False)
            tp.wait()
            target_rc = None
    if SUDO:
        subprocess.run(["sudo", "-n", "chown", "-R", f"{os.getuid()}:{os.getgid()}", str(d)], check=False)
    shutil.rmtree(d / ".rocprofv3", ignore_errors=True)
    txt = (d / "target.log").read_text(errors="replace")
    gpu = sorted(set(re.findall(r"^STEP pid=(\d+)", txt, re.M)), key=int)
    dbs = {
        re.search(r"run_(\d+)", p.name).group(1): p
        for p in (d / "out").rglob("*.db")
        if re.search(r"run_(\d+)", p.name)
    }
    lost = [p for p in gpu if not count(dbs.get(p, ""), "kernels") or (pmc and not count(dbs.get(p, ""), "pmc_events"))]
    if os.environ.get("ROCM_TEST_PROFILER_KEEP_OUTPUTS") != "1":
        shutil.rmtree(d / "out", ignore_errors=True)  # 100-250 MB per database
    rlog = (d / "rocprofv3.log").read_text(errors="replace")
    return assess(txt, rlog, kids=kids, prof_rc=prc, target_rc=target_rc, hung=hung, lost=lost)


def assess(txt: str, rlog: str, *, kids: int, prof_rc: int, target_rc: int | None, hung: bool, lost: list[str]) -> dict:
    """The run's result from the target's log, rocprofv3's log, the exit statuses and the GPU processes whose database
    lacks rows (pure)."""
    gpu = sorted(set(re.findall(r"^STEP pid=(\d+)", txt, re.M)), key=int)
    done = set(re.findall(r"^DONE pid=(\d+)", txt, re.M))
    children = re.findall(r"^PARENT child=(\d+) exit=(-?\d+) signal=(\d+)", txt, re.M)
    aborts = [line for line in txt.splitlines() if ABORT.search(line)]
    prof_killed = prof_rc in (124, 137, -9)  # rocprofv3 still running after 180 s: killed by timeout
    bad = (
        hung
        or prof_killed
        or target_rc != 0
        or len(done) != kids
        or len(gpu) != kids
        or aborts
        or lost
        or any(e != "0" for _, e, _ in children)
    )
    detach_success = int(bool(re.search(r"Detaching from PID .*:: success", rlog)))
    first = (
        re.sub(r"^\S+ \S+ +\d+ ", "", aborts[0])[:100]
        if aborts
        else (
            "rocprofv3_killed_after_180s"
            if prof_killed
            else f"target_exit_{target_rc}_no_abort_message" if target_rc not in (0, None) else "no_abort_message"
        )
    )
    return dict(
        verdict="FAIL" if bad else "ok",
        prof_rc=prof_rc,
        target_rc=target_rc,
        detach_success=detach_success,
        hung=int(hung),
        done=f"{len(done)}/{kids}",
        aborted=len(aborts),
        lost_output=",".join(lost) or "-",
        signature=first,
        target_log_tail=txt[-4000:],
        rocprofv3_log_tail=rlog[-4000:],
    )


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--rocprofv3", required=True)
    ap.add_argument("--kids", type=int, required=True)
    ap.add_argument("--seconds", type=int, required=True)
    ap.add_argument("--pmc", action="append", default=[])
    ap.add_argument("opts", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    opts = a.opts[1:] if a.opts and a.opts[0] == "--" else a.opts
    sys.stdout.write("\nPROFILER_NODE_RESULT " + json.dumps(run(a, opts), sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

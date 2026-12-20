# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One run of fork_flush raise for the fork-during-signal-flush case (node side, standard library only).

  fork_flush_driver.py --bin B --log L --kernels K --want N [--check-only] [-- PREFIX...]

Runs PREFIX + [B, raise, K] in its own session with a LIMIT_S (180 s) wall limit. When the run is still going at the
limit it is a hung run: the fork_flush processes still alive (the parent included) are listed, whether they hold
/dev/kfd, and the thread stacks of the main fork_flush process and of its first fork child are kept, all before the
run's process tree is killed (``timed_out``). A run that ends is followed by a 5 s wait, then fork_flush processes of
this binary that are still alive (children stuck after the run) are listed the same way, the first one's stacks kept,
and they are killed. Stacks come from the node helper (``stacks.record``: gdb through sudo -n, else as this user; a
note says why there are none); the process tree and its kill from ``procs.ProcessTree``. --check-only only reports
leftovers already running. Prints ``PROFILER_NODE_RESULT <json>``: rc (shell form), timed_out, leftover count,
holding_kfd, fork_step_ok, the RESULT line, stacks (one record per kept stack), and the summary fields
stack_in_sdk_fork_handler (a kept stack is in rocprofiler-sdk's fork handler), stack_file and stack_note (why there are
no stacks).
"""

from __future__ import annotations

import argparse
import contextlib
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
import stacks

NODE_HELPER = _node_helper_path.HELPER
LIMIT_S = 180
NAME = "fork_flush"


def leftovers(binary: str) -> list[int]:
    """Live (not zombie) fork_flush processes of *binary*."""
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            ours = (d / "comm").read_text().strip() == NAME and os.readlink(d / "exe") == binary
            if ours and stacks.live(int(d.name)):
                out.append(int(d.name))
        except OSError:
            pass
    return sorted(out)


def is_fork_child(pid: int) -> bool:
    return stacks.comm(stacks.ppid(pid)) == NAME


def take_stacks(pids: list[int], prefix: str) -> list[dict]:
    """Stacks of the main fork_flush process (when alive) and of its first fork child, in that order."""
    mains = [p for p in pids if not is_fork_child(p)][:1]
    kids = [p for p in pids if is_fork_child(p)][:1]
    return [stacks.record(p, prefix, child=False) for p in mains] + [stacks.record(p, prefix, child=True) for p in kids]


def kill_all(tree: procs.ProcessTree | None, pids: list[int]) -> None:
    if tree is not None:
        tree.refresh()
        tree.kill(signal.SIGKILL)
    for p in pids:  # also stuck processes that left the run's session
        with contextlib.suppress(OSError):
            os.kill(p, signal.SIGKILL)


def summarize(recs: list[dict], left: int, timed_out: bool) -> dict:
    """The summary fields of the kept stacks: in the SDK fork handler, the file to read, why there are no frames."""
    got = [r for r in recs if not r.get("note")]
    if got:
        note = ""
    elif recs:
        note = "; ".join(sorted({r["note"] for r in recs}))
    elif timed_out and not left:
        note = f"no {NAME} process alive at the time limit"
    else:
        note = ""
    first = next((r for r in recs if r.get("child")), recs[0] if recs else None)
    return {
        "stack_in_sdk_fork_handler": any(r.get("fork_handler") for r in recs),
        "stack_file": first["file"] if first else "",
        "stack_note": note,
    }


def run_group(cmd: list[str], log: str, limit: float, binary: str, prefix: str) -> dict:
    """Run *cmd* in its own session; at the time limit list the live fork_flush processes and keep their stacks before
    the process tree is killed."""
    with open(log, "w") as fh:
        p = procs.spawn_group(cmd, stdout=fh, stderr=subprocess.STDOUT)
        tree = procs.ProcessTree(p.pid)
        try:
            return {"rc": p.wait(timeout=limit), "timed_out": False}
        except subprocess.TimeoutExpired:
            tree.refresh()
            left = leftovers(binary)
            kfd = sum(1 for x in left if procs.holds_kfd(x))
            recs = take_stacks(left, prefix)
            kill_all(tree, left)
            p.wait()
            return {"rc": p.returncode, "timed_out": True, "left": left, "kfd": kfd, "stacks": recs}


def fork_step_ok(rc: int, txt: str, want: int, timed_out: bool) -> tuple[bool, str]:
    """(the run reached the fork step, its RESULT line): RESULT forks=<want> fork_errors=0, or a profiled run ended by
    the re-sent SIGTERM (rc 143) after the STEP line."""
    res_line = next(iter(re.findall(r"^RESULT.*$", txt, re.M)), "")
    if res_line:
        return f" forks={want} " in f" {res_line} " and " fork_errors=0 " in f" {res_line} ", res_line
    return (not timed_out and rc == 143 and bool(re.search(r"^STEP raised SIGTERM", txt, re.M))), res_line


def one(a: argparse.Namespace, prefix: list[str]) -> dict:
    binary = os.path.realpath(a.bin)
    base = a.log[:-4] if a.log.endswith(".log") else a.log
    g = run_group([*prefix, binary, "raise", str(a.kernels)], a.log, LIMIT_S, binary, base)
    rc = procs.shell_rc(g["rc"])
    if g["timed_out"]:
        left, kfd, recs = g["left"], g["kfd"], g["stacks"]
    else:
        time.sleep(5)
        left = leftovers(binary)
        kfd = sum(1 for p in left if procs.holds_kfd(p))
        recs = take_stacks(left, base) if left else []
        if left:
            kill_all(None, left)
            time.sleep(1)
    ok, res_line = fork_step_ok(rc, Path(a.log).read_text(errors="replace"), a.want, g["timed_out"])
    return {
        "rc": rc,
        "timed_out": g["timed_out"],
        "limit_s": LIMIT_S,
        "left": len(left),
        "kfd": kfd,
        "fork_step_ok": ok,
        "result": res_line,
        "stacks": [{k: r.get(k) for k in ("pid", "child", "file", "note", "fork_handler")} for r in recs],
        **summarize(recs, len(left), g["timed_out"]),
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--log", default="")
    ap.add_argument("--kernels", type=int, default=1000)
    ap.add_argument("--want", type=int, default=400)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("prefix", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    prefix = a.prefix[1:] if a.prefix[:1] == ["--"] else a.prefix
    res = {"left": len(leftovers(os.path.realpath(a.bin)))} if a.check_only else one(a, prefix)
    sys.stdout.write("\nPROFILER_NODE_RESULT " + json.dumps(res, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

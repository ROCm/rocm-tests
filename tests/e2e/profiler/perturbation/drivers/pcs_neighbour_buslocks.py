# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PC sampling and the rest of the node (node side). Spec: bin (opt_app), gpus (first: sampled GPU; second: victim's),
pairs (default 5).

For each method (host-trap PC sampling at 1 ms, then stochastic PC sampling at the largest interval rocprofv3-avail
lists, skipped when the GPU offers no stochastic method), `pairs` pairs: the unprofiled victim on the second GPU alone
(a launch loop `opt_app many 20000` and a CPU-only copy loop) and the same victim while a launch-heavy process (`opt_app
many 20000000`) runs under PC sampling on the first GPU (started for that pair, given 5 s, stopped with SIGTERM after);
even pairs time the victim alone first, odd pairs after the sampled run. CPU bus locks are counted system-wide with perf
(event r0125, root) over 3 s while it runs. Per pair: victim times alone and with, bus locks, whether the sampled
process was still running when the victim finished (and its exit status otherwise), its exit status after the stop, the
victim's launch-loop exit codes and whether its copy loop hit the 600 s limit, the GPU processes on the node that belong
to neither (KFD process list; not checkable in a child pid namespace). Result also: HIPFAIL lines and opt_app checks.
"""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

COPY = "b = bytearray(256 << 20)\nfor _ in range(20):\n    c = bytes(b)\n"


COPY_LIMIT = 600


def victim(s: dict, w: str, tag: str, g2: str, info: dict) -> tuple:
    """(launch-loop seconds, copy-loop seconds); info gets the launch loop's exit code and whether the copy loop hit
    its limit (its time is then the limit, a lower bound)."""
    t0 = time.monotonic()
    info["rc"] = n.run([s["bin"], "many", "20000"], f"{w}/{tag}.log", 600, env={"ROCR_VISIBLE_DEVICES": g2})
    a = time.monotonic() - t0
    t0 = time.monotonic()
    info["copy_timed_out"] = False
    try:
        subprocess.run([sys.executable, "-c", COPY], check=False, timeout=COPY_LIMIT)
    except subprocess.TimeoutExpired:
        info["copy_timed_out"] = True
    return a, time.monotonic() - t0


def buslocks():
    perf = shutil.which("perf")
    if not perf:
        return None
    r = n.privileged.run_as_root([perf, "stat", "-a", "-e", "r0125", "--", "sleep", "3"], timeout=120)
    m = re.search(r"^\s*([\d,]+)\s+r0125", r.stdout + r.stderr, re.M)
    return int(m.group(1).replace(",", "")) if m else None


def stochastic_max_interval() -> str:
    try:
        text = subprocess.run(
            ["rocprofv3-avail", "info", "--pc-sampling"], capture_output=True, text=True, timeout=120
        ).stdout.replace("\t", "")
    except (OSError, subprocess.SubprocessError):
        return ""
    meth = ""
    for line in text.splitlines():
        m = re.match(r"^ *Method *:(.*)", line)
        if m:
            meth = m.group(1).replace(" ", "")
        m = re.match(r"^ *Max_Interval *:(.*)", line)
        if m and meth == "stochastic":
            v = m.group(1).replace(" ", "")
            return v if v.isdigit() else ""
    return ""


def aggressor(s: dict, w: str, meth: str, opts: list, k: int):
    d = f"{w}/agg_{meth}_{k}"
    cmd = [
        s["rocprofv3"],
        "--pc-sampling-beta-enabled",
        *opts,
        "-d",
        d,
        "-o",
        "run",
        "--",
        s["bin"],
        "many",
        "20000000",
    ]
    return d, n.start(cmd, f"{w}/agg_{meth}_{k}.log")


def stop(a) -> int:
    for k in n.children(a.pid):
        n.signal_pid(k, signal.SIGTERM)
    n.signal_pid(a.pid, signal.SIGTERM)
    return n.wait(a, 60)


def others(tree: set) -> int | None:
    """GPU processes on the node outside the sampled process's tree and this driver (None in a child pid namespace,
    where the KFD list names host pids)."""
    if n.in_child_pidns():
        return None
    return len([p for p in n.kfd_sysfs_pids() if p not in tree and p != os.getpid()])


def main() -> None:
    s = n.spec()
    w, g2, pairs = s["work"], s["gpus"][1], int(s.get("pairs", 5))
    si = stochastic_max_interval() if s.get("stochastic") else ""
    out = {"opt_app": [], "buslocks_idle": buslocks(), "stochastic_interval": si, "methods": {}}
    meths = {
        "host_trap": [
            "--pc-sampling-unit",
            "time",
            "--pc-sampling-method",
            "host_trap",
            "--pc-sampling-interval",
            "1000",
        ]
    }
    if si:
        meths["stochastic"] = [
            "--pc-sampling-unit",
            "cycles",
            "--pc-sampling-method",
            "stochastic",
            "--pc-sampling-interval",
            si,
        ]
    for meth, opts in meths.items():
        r: dict = {"pairs": []}
        for k in range(pairs):
            # alternate which run of the pair comes first, so drift does not always favour one side
            alone_first = k % 2 == 0
            va: dict = {}
            vw: dict = {}
            alone = victim(s, w, f"victim_alone_{meth}_{k}", g2, va) if alone_first else None
            d, a = aggressor(s, w, meth, opts, k)
            time.sleep(5)
            started = a.poll() is None
            bl = buslocks() if started else None
            tree = set(n.descendants(a.pid))
            other = others(tree)
            with_ = victim(s, w, f"victim_next_to_{meth}_{k}", g2, vw) if started else None
            running = a.poll() is None
            rc = None if running else n.procs.shell_rc(a.returncode)
            stop_rc = stop(a)
            if not alone_first:
                time.sleep(3)
                alone = victim(s, w, f"victim_alone_{meth}_{k}", g2, va)
            out["opt_app"].append(n.opt_app_check(f"{w}/victim_alone_{meth}_{k}.log", f"victim_alone_{meth}_{k}"))
            pair = {
                "alone": alone,
                "with": with_,
                "buslocks": bl,
                "running_at_end": running,
                "agg_rc": rc,
                "agg_stop_rc": stop_rc if running else rc,
                "alone_first": alone_first,
                "victim_rc": {"alone": va.get("rc"), "with": vw.get("rc")},
                "copy_timed_out": {"alone": va.get("copy_timed_out"), "with": vw.get("copy_timed_out")},
            }
            pair["other_gpu_processes"] = other
            n.log(f"{meth} pair {k}: {pair}")
            if stop_rc not in (0, 143) or rc not in (None, 0):
                pair["agg_tail"] = n.read(f"{w}/agg_{meth}_{k}.log")[-1500:]
            r["pairs"].append(pair)
            r["hipfail"] = n.hipfail(f"{w}/victim_next_to_{meth}_{k}.log") if started else ""
            r["agg_check"] = n.opt_app_check(f"{w}/agg_{meth}_{k}.log", f"agg_{meth}_{k}", s["bin"], ["many", "20000"])
            n.drop(d)
            if r["hipfail"] or r["agg_check"] or not running:
                break
            time.sleep(3)
        out["methods"][meth] = r
        if r.get("hipfail"):
            break
    n.emit(out)


if __name__ == "__main__":
    main()

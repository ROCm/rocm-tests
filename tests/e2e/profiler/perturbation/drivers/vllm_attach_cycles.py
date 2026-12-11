# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Attach to a running vLLM server under load (node side). Spec: python, vllm, workloads, model, hub, tp, cycles, port.

Streaming load (the node helper's vllm_stream_load.py, concurrency 32, 512 input and 128 output tokens). An unprofiled
server gives the baseline (two 60 s rounds). A second server starts with ROCP_TOOL_ATTACH=1: a 60 s round attach-ready
but idle; `cycles` captures with rocprofv3 --attach <server pid> --attach-duration-msec 30000 --attach-sync-output
--kernel-trace (as root, children included; the same output directory each time, moved after each capture), each under a
30 s load round; a 60 s round after the last detach. Then rocprof-sys-attach (as root, one process at a time) captures
30 s on each GPU process of the server. Result: every round's LOAD line, per capture its exit code, wall time, worker
processes with kernel records and the load during it, server memory before and after the cycles, the GPU processes
running rocprofiler-register's attach thread, per rocprof-sys-attach capture its exit code and kernels.
"""

from __future__ import annotations

import contextlib
import glob
import os
import shutil
import sqlite3
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n
import _vllm as v


def load(s: dict, seconds: int, log_path: str, background: bool = False):
    cmd = [
        s["python"],
        v.STREAM_LOAD,
        s["model"],
        str(s["port"]),
        "1",
        "32",
        "512",
        "128",
        str(seconds),
    ]
    p = n.start(cmd, log_path)
    return p if background else (n.wait(p, seconds + 1800), n.first_line(log_path, r"^LOAD"))[1]


def kernels_in(d: str) -> int:
    k = 0
    for db in glob.glob(f"{d}/**/*.db", recursive=True):
        with contextlib.suppress(sqlite3.Error):
            k += sqlite3.connect(db).execute("select count(*) from kernels").fetchone()[0]
    return k


def main() -> None:
    s = n.spec()
    w = s["work"]
    os.environ["PATH"] = s["path_prepend"] + os.pathsep + os.environ.get("PATH", "")
    serve = [
        s["model"],
        "--tensor-parallel-size",
        str(s["tp"]),
        "--gpu-memory-utilization",
        "0.8",
        "--max-model-len",
        "4096",
    ]
    out: dict = {"rounds": {}}
    srv = v.Server(w, "none", s["port"], s["hub"])
    srv.start(s["vllm"], serve)
    if not srv.wait():
        srv.stop()
        n.emit({"server_failed": "none"})
        return
    load(s, 20, f"{w}/warm.log")
    for r in ("base1", "base2"):
        out["rounds"][r] = load(s, 60, f"{w}/{r}.log")
    srv.stop()
    rd = v.Server(w, "ready", s["port"], s["hub"])
    rd.start(s["vllm"], serve, env={"ROCP_TOOL_ATTACH": "1"})
    if not rd.wait():
        rd.stop()
        out["server_failed"] = "ready"
        n.emit(out)
        return
    sp = rd.proc.pid
    load(s, 20, f"{w}/warm2.log")
    gp = rd.gpu_pids()
    out["gpu_processes"] = len(gp)
    out["with_attach_thread"] = sum(
        1 for p in gp if any(n.read(t).strip() == "rocp-bg-attach" for t in glob.glob(f"/proc/{p}/task/*/comm"))
    )
    out["rounds"]["idle"] = load(s, 60, f"{w}/idle.log")
    out["mem0"], out["caps"] = rd.rss_mb(), []
    for i in range(1, int(s["cycles"]) + 1):
        d, cur = f"{w}/cap/c{i}", f"{w}/cap/cur"
        n.drop(d, cur)
        lp = load(s, 30, f"{w}/cap_load_{i}.txt", background=True)
        t0 = time.monotonic()
        cmd, env = n.as_root(
            [
                "timeout",
                "300",
                s["rocprofv3"],
                "--attach",
                str(sp),
                "--attach-duration-msec",
                "30000",
                "--attach-sync-output",
                "--kernel-trace",
                "--output-format",
                "csv",
                "-d",
                f"{cur}/%pid%",
                "-o",
                "run",
            ]
        )
        rc = n.run(cmd, f"{w}/cap_{i}.log", 360, env=env)
        wall = round(time.monotonic() - t0, 1)
        n.wait(lp, 1800)
        time.sleep(5)
        n.chown_back(cur)
        if os.path.isdir(cur):
            shutil.move(cur, d)
        c = {
            "rc": rc,
            "wall_s": wall,
            "workers_with_kernels": n.ranks_with_kernels(d),
            "load": n.first_line(f"{w}/cap_load_{i}.txt", r"^LOAD"),
            "rss_mb": rd.rss_mb(),
        }
        out["caps"].append(c)
        n.log(f"cycle {i}: {c}")
        if i > 2:
            n.drop(d)
    out["mem1"] = rd.rss_mb()
    out["rounds"]["after"] = load(s, 60, f"{w}/after.log")
    out["sys"] = []
    for p in rd.gpu_pids():
        sd = f"{w}/sys_{p}"
        n.drop(sd)
        lp = load(s, 30, f"{w}/sys_load_{p}.txt", background=True)
        cmd, env = n.as_root(
            ["timeout", "300", "rocprof-sys-attach", "-p", str(p), "-d", "30", "-F", "rocpd", "-o", sd],
            {"ROCPROFSYS_USE_ROCPD": "1"},
        )
        src = n.run(cmd, f"{w}/sys_{p}.log", 360, env=env)
        n.wait(lp, 1800)
        n.chown_back(sd)
        out["sys"].append({"pid": p, "rc": src, "kernels": kernels_in(sd)})
        n.log(f"rocprof-sys-attach pid {p}: {out['sys'][-1]}")
    rd.stop()
    n.emit(out)


if __name__ == "__main__":
    main()

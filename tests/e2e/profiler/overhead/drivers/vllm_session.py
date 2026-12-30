#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One vLLM serving session: start servers, wait for /health, run the steps, stop the servers; prints one JSON line.

  vllm_session.py --spec '<json>'

spec: {"servers": [{"argv": [...], "env": {...}, "unset": [...], "log": path, "port": p}], "start_timeout": s,
       "steps": [{"tag": t, "run": [...], "timeout": s} | {"tag": t, "post": url}], "stop_timeout": s}
Each server runs in its own session (node helper ``vllm_server.Server``); this driver is a child subreaper and follows
each server's process tree (the session, descendants that started their own session, orphans reparented here).
Steps run only when every server answered /health with 200; a step's "run" output is kept in <log of server 0>.<tag>.log
and its first LOAD line returned. Stop: SIGINT to each server's process group (profilers write their output), then
after stop_timeout SIGKILL to the group and to every live process of its tree or session; "left" lists what still
runs. Result: {"started", "start_s", "steps": {tag: {...}}, "stop_s", "left": [pids], "exited": [server indices that
exited during start-up]}.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time

import _node_helper_path  # puts the node helper on sys.path
import procs as proc_tree
import vllm_server

NODE_HELPER = _node_helper_path.HELPER


http = vllm_server.http


def start(servers: list[dict]) -> list[vllm_server.Server]:
    out = []
    for s in servers:
        srv = vllm_server.Server(
            s["argv"], log=s["log"], port=s["port"], env=s.get("env", {}), unset=s.get("unset", []), adopt=True
        )
        srv.start()
        out.append(srv)
    return out


def run_steps(spec: dict) -> dict:
    res: dict = {}
    base = spec["servers"][0]["log"]
    for st in spec.get("steps", []):
        tag = st["tag"]
        t0 = time.monotonic()
        if "post" in st:
            res[tag] = {"http": http(st["post"], "POST", st.get("timeout", 3600)), "seconds": 0.0}
        else:
            log = f"{base}.{tag}.log"
            with open(log, "w") as fh:
                try:
                    rc = subprocess.call(
                        st["run"], stdout=fh, stderr=subprocess.STDOUT, timeout=st.get("timeout", 3600)
                    )
                except subprocess.TimeoutExpired:
                    rc = 124
            with open(log, errors="replace") as fh:
                line = next((x.strip() for x in fh if x.startswith("LOAD")), "")
            res[tag] = {"rc": rc, "load": line}
        res[tag]["seconds"] = round(time.monotonic() - t0, 1)
        print(f"[vllm_session] {tag}: {res[tag]}", flush=True)
    return res


def main(argv: list[str]) -> int:
    spec = json.loads(argv[argv.index("--spec") + 1])
    servers = spec["servers"]
    out: dict = {"started": False, "steps": {}, "exited": []}
    t0 = time.monotonic()
    proc_tree.set_child_subreaper()
    srvs = start(servers)
    try:
        ok, exited = vllm_server.wait_up(
            srvs, float(spec.get("start_timeout", 1800)), log=lambda m: print(f"[vllm_session] {m}", flush=True)
        )
        out.update(started=ok, exited=exited, start_s=round(time.monotonic() - t0, 1))
        print(f"[vllm_session] started={ok} after {out['start_s']} s exited={exited}", flush=True)
        if ok:
            out["steps"] = run_steps(spec)
    finally:
        t1 = time.monotonic()
        out["left"] = vllm_server.stop_all(srvs, float(spec.get("stop_timeout", 300)))
        out["stop_s"] = round(time.monotonic() - t1, 1)
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Serving soak with periodic profiling windows (node side). Spec: python, vllm, workloads, model, hub, tp, seconds,
window_every_s, port, inline, max_rss_pct, serve_args (the model's pinned revision for `vllm serve`).

A vLLM server (tensor parallel `tp`, GPU graphs) with the engine's torch.profiler configured (stack recording off) runs
for `seconds`. Load runs in one-minute rounds (1,024 input and 256 output tokens, streaming) whose concurrency follows
one daily curve over the run (8 at the start and end, 64 at the middle). Every `window_every_s` seconds a 30 s window is
opened through /start_profile and /stop_profile (the client gives up on /stop_profile after 600 s); the window's trace
files are counted. With `inline`, the server runs with ROCPROFILER_QUEUE_INTERPOSITION unset. The soak stops early when
the server's memory passes `max_rss_pct` of the host's. Result: a MINUTE line per round, a WINDOW line per window,
whether the server was alive at the end, its memory before the first window, why it stopped early, the requested
seconds and the seconds the load ran.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n
import _vllm as v


def post(url: str, limit: float) -> str:
    req = urllib.request.Request(url, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=limit) as r:  # nosec B310
            return str(r.status)
    except urllib.error.HTTPError as e:
        return str(e.code)
    except OSError:
        return "000"


def window(s: dict, srv, tpd: str, k: int, t0: float, out: list) -> None:
    port = s["port"]
    post(f"http://127.0.0.1:{port}/start_profile", 600)
    time.sleep(30)
    a = time.monotonic()
    sc = post(f"http://127.0.0.1:{port}/stop_profile", 600)
    stop_s = round(time.monotonic() - a, 1)
    time.sleep(10)
    wd = f"{tpd}/w{k}"
    os.makedirs(wd, exist_ok=True)
    for f in os.listdir(tpd):
        if os.path.isfile(f"{tpd}/{f}"):
            os.replace(f"{tpd}/{f}", f"{wd}/{f}")
    r = subprocess.run(
        [s["python"], f"{s['workloads']}/count_torch_traces.py", wd], capture_output=True, text=True, timeout=1800
    )
    tr = next((x for x in r.stdout.splitlines() if x.startswith("TRACES")), "TRACES")
    line = f"WINDOW k={k} at_s={round(time.monotonic() - t0)} stop_http={sc} stop_s={stop_s} rss_mb={srv.rss_mb()} {tr}"
    out.append(line)
    n.log(line[:300])
    if k > 1:
        n.drop(wd)


def main() -> None:
    s = n.spec()
    w = s["work"]
    tpd = f"{w}/tp"
    n.drop(tpd)
    os.makedirs(tpd)
    cfg = json.dumps({"profiler": "torch", "torch_profiler_dir": tpd, "torch_profiler_with_stack": False})
    srv = v.Server(w, "soak", s["port"], s["hub"])
    srv.start(
        s["vllm"],
        [
            s["model"],
            *s.get("serve_args", []),
            "--tensor-parallel-size",
            str(s["tp"]),
            "--gpu-memory-utilization",
            "0.85",
            "--max-model-len",
            "4096",
            "--profiler-config",
            cfg,
        ],
        unset=("ROCPROFILER_QUEUE_INTERPOSITION",) if s.get("inline") else (),
    )
    if not srv.wait():
        srv.stop()
        n.emit({"server_failed": True})
        return
    load = [s["python"], v.STREAM_LOAD, s["model"], str(s["port"])]
    n.run([*load, "16", "16", "1024", "32"], f"{w}/warm.log", 1800)
    maxrss = int(int(n.read("/proc/meminfo").split("MemTotal:")[1].split()[0]) / 1024 * float(s["max_rss_pct"]) / 100)
    out = {"rss_before": srv.rss_mb(), "minutes": [], "windows": [], "early": "", "requested_s": int(s["seconds"])}
    t0, nxt, k, i, threads = time.monotonic(), float(s["window_every_s"]), 0, 0, []
    dur = float(s["seconds"])
    while time.monotonic() - t0 < dur:
        el = round(time.monotonic() - t0)
        inw = 0
        if el >= nxt:
            k += 1
            th = threading.Thread(target=window, args=(s, srv, tpd, k, t0, out["windows"]))
            th.start()
            threads.append(th)
            nxt += float(s["window_every_s"])
            inw = 1
        c = int(8 + 56 * (0.5 - 0.5 * math.cos(6.283185 * el / dur)) + 0.5)
        n.run([*load, str(c), str(c), "1024", "256", "60"], f"{w}/minute.log", 1900)
        i += 1
        line = f"MINUTE i={i} at_s={el} conc={c} window={inw} {n.first_line(f'{w}/minute.log', r'^LOAD')}"
        out["minutes"].append(line)
        if i % 30 == 1:
            n.log(f"minute {i} ({el}s): {line[:200]}")
        if not srv.alive():
            out["early"] = f"server_exited_at_{el}s"
            n.log("server exited")
            break
        if srv.rss_mb() >= maxrss:
            out["early"] = f"server_rss_{srv.rss_mb()}MB_passed_{maxrss}MB_at_{el}s"
            n.log(f"stopping early: {out['early']}")
            break
    out["ran_s"] = round(time.monotonic() - t0)
    for th in threads:
        th.join()
    out["alive"] = srv.alive()
    srv.stop()
    n.emit(out)


if __name__ == "__main__":
    main()

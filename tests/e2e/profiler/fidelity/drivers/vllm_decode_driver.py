# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""vLLM server steps of the graph-decode case. Run with the interpreter that has vLLM; each subcommand prints one
PROFILER_NODE_RESULT JSON line.

  vllm_decode_driver.py cached --model M [--hub DIR] [--revision R]
      Whether the model resolves offline at revision R (default: as cached), in DIR (then used as HF_HUB_CACHE) or
      else in the default cache.
  vllm_decode_driver.py pick-tp --model M --max N --ngpu G --mem-gb X [--util U] [--forced TP] [--hub DIR]
                                [--revision R]
      Tensor-parallel size: TP if forced, else the largest power of two up to N and G that divides the attention heads
      (and the KV heads, or is a multiple of them); the weights * 1.3 must fit TP * X * U.
  vllm_decode_driver.py serve --tag T --port P --out D --model M --rounds R1[,R2] [--prefix JSON] [--hub DIR]
                              [--wait-s S] -- <vllm serve args>
      Starts `[prefix] vllm serve <args> --port P` in its own session with every GPU visible (TMPDIR through a short
      link, in a private directory under /tmp, into D/tmp: vLLM's IPC socket paths are limited), waits for /health,
      runs each round (a warm-up, then batch sizes 64 and 256 x output lengths 64 and 192 with 128 input tokens,
      requests starting together; each load client limited to LOAD_LIMIT_S, a client that runs longer is killed and its
      line reads "LOAD errors=timeout"), and stops the server (SIGINT to its group, SIGKILL of every process of its
      session after 300 s; node helper vllm_server). Result: up, rounds {R: [[B, N, LOAD line]]}, graph_capture_logs,
      server log tail.
  vllm_decode_driver.py analyze --out D --tp TP --mode K --prefix PX --rounds-file F
      Workers with kernels in the profiled rounds, kernels per decode step per worker and batch size (the kernels of the
      192-token round minus the 64-token round over the 128 extra steps, counted in each round's CLOCK_BOOTTIME window),
      the largest deviation from the median worker, and inter-token latency against the rounds of the two unprofiled
      servers (none, before the profiled server, and none2, after it). A LOAD line without a key the analysis needs
      (boot_start_ns, boot_end_ns, itl_p50_ms; for example after a round with request errors) is not an error: the
      result lists it under "<prefix>analysis_missing" and leaves out what it would have given (no worker counts
      without the profiled rounds' time window, no latency for that batch size).
"""

from __future__ import annotations

import argparse
import bisect
import csv
import glob
import json
import os
from pathlib import Path
import re
import statistics as st
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _node_helper_path  # noqa: E402 - puts the node_helper directory on sys.path
import vllm_server  # noqa: E402

NODE_HELPER = _node_helper_path.HELPER

MARKER = "PROFILER_NODE_RESULT "
SHAPES = [(64, 64), (64, 192), (256, 64), (256, 192)]
LOAD_LIMIT_S = 1200


def emit(res: dict) -> None:
    print(MARKER + json.dumps(res), flush=True)


def _snapshot(model: str, hub: str | None, revision: str | None = None) -> str:
    from huggingface_hub import snapshot_download

    if hub:
        os.environ["HF_HUB_CACHE"] = hub  # for the vLLM server started later by this process
    os.environ["HF_HUB_OFFLINE"] = "1"
    # cache_dir explicitly: huggingface_hub reads HF_HUB_CACHE when it is imported, before the line above
    return snapshot_download(
        model, revision=revision or None, local_files_only=True, cache_dir=hub or None
    )  # nosec B615 - offline lookup at the pinned revision


def cmd_cached(a) -> dict:
    for hub in ([a.hub] if a.hub else []) + [None]:
        try:
            _snapshot(a.model, hub, a.revision)
            return {"cached": True, "hub": hub or ""}
        except Exception as e:
            err = str(e)[-200:]
            os.environ.pop("HF_HUB_CACHE", None)
    return {"cached": False, "error": err}


def cmd_pick_tp(a) -> dict:
    d = _snapshot(a.model, a.hub, a.revision)
    cfg = json.loads(Path(d, "config.json").read_text())
    cfg = cfg.get("text_config", cfg)
    heads = cfg.get("num_attention_heads", 1)
    kv = cfg.get("num_key_value_heads", heads)
    gb = sum(os.path.getsize(f) for f in glob.glob(os.path.join(d, "*.safetensors"))) / 2**30

    def ok(tp: int) -> bool:
        return heads % tp == 0 and (kv % tp == 0 or tp % kv == 0)

    if a.forced:
        tp = int(a.forced)
        if tp > a.ngpu:
            return {"tp": None, "why": f"needs_{tp}_gpus"}
    else:
        tp = 1
        while tp * 2 <= min(a.max, a.ngpu) and ok(tp * 2):
            tp *= 2
    if gb * 1.3 > tp * a.mem_gb * a.util:
        return {"tp": None, "why": f"model_{gb:.0f}GB_does_not_fit_tp{tp}"}
    return {"tp": tp, "info": f"model_gb={gb:.1f}"}


def load(a, b: int, n: int, limit_s: float = LOAD_LIMIT_S) -> str:
    cmd = [sys.executable, str(Path(NODE_HELPER) / "vllm_stream_load.py"), a.model, str(a.port), str(b), str(b), "128"]
    try:
        r = subprocess.run([*cmd, str(n)], capture_output=True, text=True, check=False, timeout=limit_s)
    except subprocess.TimeoutExpired:
        return f"LOAD requests={b} errors=timeout limit_s={limit_s:g}"
    return next((x for x in (r.stdout + r.stderr).splitlines() if x.startswith("LOAD")), "")


def cmd_serve(a) -> dict:
    out = Path(a.out)
    vllm = str(Path(sys.executable).with_name("vllm"))
    vllm = vllm if os.access(vllm, os.X_OK) else "vllm"
    serve = a.serve[1:] if a.serve and a.serve[0] == "--" else a.serve
    env = {"HF_HUB_OFFLINE": "1", **({"HF_HUB_CACHE": a.hub} if a.hub else {})}
    slog = out / f"{a.tag}_server.log"
    srv = vllm_server.Server(
        [*json.loads(a.prefix or "[]"), vllm, "serve", *serve, "--port", str(a.port)],
        log=slog,
        port=a.port,
        env=env,
        unset=("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"),
        short_tmp=out / "tmp",
    )
    t0 = time.monotonic()
    srv.start()
    up = srv.wait(a.wait_s)
    rounds: dict = {}
    if up:
        for r in a.rounds.split(","):
            load(a, 32, 32)
            rounds[r] = [[b, n, load(a, b, n)] for b, n in SHAPES]
    stop_s = srv.stop(300)
    up_s = round(time.monotonic() - t0, 1)
    text = slog.read_text(errors="replace")
    return {
        "up": up,
        "up_s": up_s,
        "stop_s": stop_s,
        "rounds": rounds,
        "graph_capture_logs": len(re.findall(r"graph capturing finished", text, re.I)),
        "server_log_tail": text[-3000:],
    }


def _kv(line: str) -> dict:
    return dict(re.findall(r"(\w+)=([-\d.na]+)", line or ""))


def _num(rm: dict, name: str, b: int, n: int, key: str, missing: list[str]):
    """rm[(b, n)][key] as a number, or None with "<name>_B<b>_N<n>:<key>" added to *missing*."""
    v = rm.get((b, n), {}).get(key)
    try:
        return float(v) if key.startswith("itl") else int(v)
    except (TypeError, ValueError):
        missing.append(f"{name}_B{b}_N{n}:{key}")
        return None


def cmd_analyze(a) -> dict:
    rounds = json.loads(Path(a.rounds_file).read_text())

    def rmap(name: str) -> dict:
        return {(int(b), int(n)): _kv(line) for b, n, line in rounds.get(name, [])}

    none, none2, kern = rmap("none"), rmap("none2"), rmap(a.mode)
    missing: list[str] = []
    starts: dict[str, list[int]] = {}
    for f in glob.glob(f"{a.out}/kt_{a.mode}/**/*kernel_trace.csv", recursive=True):
        with open(f, newline="", errors="replace") as fh:
            s = sorted(int(r["Start_Timestamp"]) for r in csv.DictReader(fh) if r.get("Start_Timestamp", "").isdigit())
        if s:
            starts[f.split(f"/kt_{a.mode}/")[1].split("/")[0]] = s

    def count(s: list[int], lo: int, hi: int) -> int:
        return bisect.bisect_right(s, hi) - bisect.bisect_left(s, lo)

    px, m = a.prefix, a.mode
    win = {
        (b, n): (_num(kern, m, b, n, "boot_start_ns", missing), _num(kern, m, b, n, "boot_end_ns", missing))
        for b, n in SHAPES
    }
    res: dict = {}
    complete = all(None not in w for w in win.values())
    workers: list[str] = []
    if complete:
        lo, hi = win[(64, 64)][0], win[(256, 192)][1]
        workers = [pid for pid, s in starts.items() if count(s, lo, hi) > 0]
        res[f"{px}workers_with_kernels"] = len(workers)
    worst = 0.0
    for b in (64, 256):
        med = None
        if complete:
            per = [(count(starts[pid], *win[(b, 192)]) - count(starts[pid], *win[(b, 64)])) / 128 for pid in workers]
            med = st.median(per) if per else 0
            dev = max((abs(p - med) / med for p in per), default=1.0) if med else 1.0
            worst = max(worst, dev)
            res[f"{px}B{b}_kernels_per_step"] = round(med, 1)
            res[f"{px}B{b}_worker_dev_pct"] = round(100 * dev, 2)
        n1 = _num(none, "none", b, 192, "itl_p50_ms", missing)
        n2 = _num(none2, "none2", b, 192, "itl_p50_ms", missing)
        itl_k = _num(kern, m, b, 192, "itl_p50_ms", missing)
        if n1 is None or n2 is None or itl_k is None or not (n1 > 0 and n2 > 0):
            continue
        itl_n = st.median([n1, n2])
        res.update(
            {
                f"B{b}_itl_none_ms": round(itl_n, 2),
                f"B{b}_itl_none_servers_ms": [round(n1, 3), round(n2, 3)],
                f"{px}B{b}_itl_kernel_ms": round(itl_k, 2),
                f"{px}B{b}_itl_overhead_pct": round(100 * (itl_k / itl_n - 1), 2),
                f"B{b}_spread_pct": round(100 * abs(n1 - n2) / itl_n, 2),
            }
        )
        if med is not None:
            res[f"{px}B{b}_cost_us_per_kernel"] = round(1e3 * (itl_k - itl_n) / med, 2) if med else -1
    if complete:
        res[f"{px}worst_worker_dev_pct"] = round(100 * worst, 2)
    if missing:
        res[f"{px}analysis_missing"] = missing
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    s = sub.add_parser("cached")
    s.add_argument("--model", required=True)
    s.add_argument("--hub")
    s.add_argument("--revision", default="")
    s = sub.add_parser("pick-tp")
    s.add_argument("--model", required=True)
    s.add_argument("--max", type=int, required=True)
    s.add_argument("--ngpu", type=int, required=True)
    s.add_argument("--mem-gb", type=float, required=True)
    s.add_argument("--util", type=float, default=0.85)
    s.add_argument("--forced", default="")
    s.add_argument("--hub")
    s.add_argument("--revision", default="")
    s = sub.add_parser("serve")
    s.add_argument("--tag", required=True)
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--rounds", required=True)
    s.add_argument("--prefix", default="[]")
    s.add_argument("--hub")
    s.add_argument("--wait-s", type=float, default=1800)
    s.add_argument("serve", nargs=argparse.REMAINDER)
    s = sub.add_parser("analyze")
    s.add_argument("--out", required=True)
    s.add_argument("--tp", type=int, required=True)
    s.add_argument("--mode", required=True)
    s.add_argument("--prefix", default="")
    s.add_argument("--rounds-file", required=True)
    a = ap.parse_args()
    steps = {"cached": cmd_cached, "pick-tp": cmd_pick_tp, "serve": cmd_serve, "analyze": cmd_analyze}
    emit(steps[a.step](a))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

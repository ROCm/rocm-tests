# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.profiler started and stopped 20 times in a running training loop (node side). Spec: python, repeats, orders.

Each process: 10 warm-up steps, a 20-step baseline, then 20 cycles of 5 steps (the cycle's own baseline), 3 steps
(inside a torch.profiler window for the profiled kinds), 3 recovery steps and 5 measured steps. One warm-up process
(ctrl, not measured) runs first; then `repeats` rounds of the four kinds, each round in the order the spec's `orders`
gives (seeded by the case; default fixed): prof (window results read after the loop), ctrl (no profiler), prof_read
(results read right after each stop), ctrl_burst (no profiler; a pure-Python burst as long as the latest prof_read's
median stop+read time where the window ends; the case orders prof_read before ctrl_burst in every round). The profiler's
start is inside the first profiled step's time and its stop inside the last one's; the SS line ends with every step
after the warm-up (``steps_ms``: the 20 baseline steps, then 16 per cycle). Each process is watched (no output for 300 s
= hung; 1800 s limit). Result: the warm-up process and per process its kind, exit code, hung, SS line and (when it
failed) console tail; the loop stops at the first hang or missing SS line.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

SS = r"""import statistics, sys, time, torch, torch.nn as nn
from torch.profiler import profile, ProfilerActivity
mode = sys.argv[1]
burst_s = float(sys.argv[2]) / 1e3 if len(sys.argv) > 2 else 0.0
prof = mode in ("prof", "prof_read")
m = nn.TransformerEncoder(nn.TransformerEncoderLayer(256, 4, 1024, batch_first=True), 2).cuda()
opt = torch.optim.AdamW(m.parameters()); x = torch.randn(8, 128, 256, device="cuda")
steps = []
def step(before=None, after=None):
    t = time.perf_counter()
    if before: before()
    opt.zero_grad(); m(x).pow(2).mean().backward(); opt.step()
    if after: after()
    torch.cuda.synchronize()
    d = time.perf_counter() - t; steps.append(d)
    return d
def has_gpu(p):
    return any(e.device_type.name == "CUDA" for e in p.events())
for _ in range(10): step()
steps.clear()
base = statistics.median(step() for _ in range(20)); empty, local, glob, read, kept = 0, [], [], [], []
for c in range(20):
    pre = statistics.median(step() for _ in range(5))
    p = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) if prof else None
    stop_s = []
    def stop():
        t = time.perf_counter(); p.__exit__(None, None, None); stop_s.append(time.perf_counter() - t)
    step(before=p.__enter__ if p else None)
    step()
    step(after=stop if p else None)
    if prof:
        t = time.perf_counter()
        if mode == "prof_read":
            empty += not has_gpu(p)
        else:
            kept.append(p)
        read.append(stop_s[0] + time.perf_counter() - t)
    elif burst_s:
        t, k = time.perf_counter(), 0
        while time.perf_counter() - t < burst_s: k += 1
    for _ in range(3): step()
    a = statistics.median(step() for _ in range(5))
    local.append(a / pre - 1); glob.append(a / base - 1)
empty += sum(not has_gpu(p) for p in kept)
pct = lambda v: f"{100 * v:.1f}"
print(f"SS mode={mode} base_ms={1e3*base:.3f} end_ms={1e3*base*(1+statistics.median(glob)):.3f} "
      f"median_after_stop_pct={pct(statistics.median(local))} worst_after_stop_pct={pct(max(local))} "
      f"empty_windows={empty} "
      f"stop_ms={1e3*statistics.median(read) if read else 0:.1f} burst_ms={1e3*burst_s:.1f} "
      f"steps_ms={','.join(f'{1e3 * v:.3f}' for v in steps)}")
"""


KINDS = ("prof", "ctrl", "prof_read", "ctrl_burst")


def one(s: dict, w: str, k: str, r, burst: str) -> dict:
    lg = f"{w}/{k}_{r}.log"
    rc, hung = n.run_watch([s["python"], f"{w}/ss.py", k, *([burst] if k == "ctrl_burst" else [])], lg, 300, 1800)
    line = n.first_line(lg, r"^SS")
    n.log(f"{k} {r} rc={rc} hung={int(hung)} {line}")
    tail = n.read(lg)[-2000:] if rc != 0 or hung or not line else ""
    return {"run": r, "kind": k, "rc": rc, "hung": hung, "line": line, "tail": tail}


def main() -> None:
    s = n.spec()
    w = s["work"]
    with open(f"{w}/ss.py", "w") as fh:
        fh.write(SS)
    reps = int(s.get("repeats", 5))
    orders = s.get("orders") or [list(KINDS)] * reps
    warm = one(s, w, "ctrl", "warmup", "0")
    out = {"warmup": warm, "runs": []}
    if warm["hung"] or not warm["line"] or warm["rc"] != 0:
        n.emit(out)
        return
    burst = "0"
    for r, kinds in enumerate(orders[:reps], 1):
        for k in kinds:
            res = one(s, w, k, r, burst)
            out["runs"].append(res)
            if res["hung"] or not res["line"]:
                n.emit(out)
                return
            if k == "prof_read":
                burst = n.field(res["line"], "stop_ms") or "0"
    n.emit(out)


if __name__ == "__main__":
    main()

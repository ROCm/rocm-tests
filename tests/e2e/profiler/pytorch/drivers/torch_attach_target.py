# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Attach target: a PyTorch loop with NVTX ranges that a profiler attaches to.

  python3 torch_attach_target.py <seconds> [tprof_at_s]
Prints STEP lines (per-step ms). If tprof_at_s is given, opens a torch.profiler window of 5 steps at
that time and prints TPROF_WINDOW gpu_events=<n>.
"""

import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

secs = float(sys.argv[1])
tp_at = float(sys.argv[2]) if len(sys.argv) > 2 else None
a = torch.randn(2048, 2048, device="cuda")
t0 = time.perf_counter()
i = 0
done_tp = False
while True:
    s = time.perf_counter()
    torch.cuda.nvtx.range_push("step")
    for _ in range(20):
        a = torch.tanh(a @ a * 1e-3)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    now = time.perf_counter()
    print(f"STEP i={i} t_s={now - t0:.3f} ms={(now - s) * 1e3:.3f}", flush=True)
    i += 1
    if tp_at is not None and not done_tp and now - t0 > tp_at:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            for _ in range(5):
                for _ in range(20):
                    a = torch.tanh(a @ a * 1e-3)
            torch.cuda.synchronize()
        n = sum(1 for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA)
        print(f"TPROF_WINDOW gpu_events={n} expected={5 * 20 * 3}", flush=True)
        done_tp = True
    if now - t0 > secs:
        break
print("DONE", flush=True)

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.profiler (Kineto) on a training step, in one process.

  python3 torch_prof_bench.py <none|cuda> [train|tiny]
none: no profiler; cuda: torch.profiler with CPU and CUDA activities around the measured steps.
workload: train (default; transformer layer forward + backward + step) | tiny (500 tiny kernels per step).
Prints one line: TPROF {json} with gpu_events (GPU events in the profile, cuda only) and median_ms per step.
"""

import json
import os
import statistics
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile, record_function

cfg = sys.argv[1]
wl = sys.argv[2] if len(sys.argv) > 2 else "train"
dev = "cuda"
torch.manual_seed(0)
if wl == "train":
    layer = torch.nn.TransformerEncoderLayer(1024, 16, 4096, batch_first=True, dtype=torch.bfloat16, device=dev)
    opt = torch.optim.SGD(layer.parameters(), lr=1e-4)
    x = torch.randn(8, 512, 1024, dtype=torch.bfloat16, device=dev)

    def step():
        opt.zero_grad(set_to_none=True)
        with record_function("fwd"):
            y = layer(x)
        with record_function("bwd"):
            y.float().square().mean().backward()
        opt.step()

else:
    t = torch.zeros(1024, device=dev)

    def step():
        for _ in range(500):
            t.add_(1)


WARM, STEPS = 10, 40
for _ in range(WARM):
    step()
torch.cuda.synchronize()
times = []
out = {"config": cfg, "workload": wl, "register": os.environ.get("ROCPROFILER_REGISTER_ENABLED", "default")}


def timed_steps(n):
    for _ in range(n):
        a = time.perf_counter()
        step()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - a) * 1e3)


def gpu_events(p):
    return sum(1 for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA)


if cfg == "none":
    timed_steps(STEPS)
elif cfg == "cuda":
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        timed_steps(STEPS)
    out["gpu_events"] = gpu_events(p)
else:
    sys.exit(f"unknown config {cfg}")
if times:
    out["median_ms"] = round(statistics.median(times), 3)
print("TPROF " + json.dumps(out), flush=True)

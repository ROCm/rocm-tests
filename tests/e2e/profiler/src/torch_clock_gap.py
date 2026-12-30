# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""N matmuls and one device-to-host copy between host time stamps in CLOCK_BOOTTIME and CLOCK_MONOTONIC.

  torch_clock_gap.py <tprof|plain> <outdir> [N]

  tprof  torch.profiler (CPU + CUDA) around the work; trace <outdir>/tprof.json; prints
         "RESULT n=N profiler_gpu_events=.. trace_kernels=.. trace_gpu_memcpy=.. trace_runtime=.."
  plain  no in-process profiler (the reference, and the workload rocprofv3 traces)
Both print "WINDOW boottime_start=.. boottime_end=.. monotonic_start=.. monotonic_end=.. ok=1|0" (ns): records of the
work fall inside the window of whichever clock the profiler time-stamps with. A warm-up matmul and copy run before the
window, so library loading and first-use costs stay outside it.
"""

import json
import os
import sys
import time

import torch

mode, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
os.makedirs(out, exist_ok=True)
x = torch.randn(1024, 1024, device="cuda")
y = x @ x
y.cpu()
torch.cuda.synchronize()
prof = None
if mode == "tprof":
    prof = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    )
    prof.__enter__()
b0, m0 = time.clock_gettime_ns(time.CLOCK_BOOTTIME), time.clock_gettime_ns(time.CLOCK_MONOTONIC)
for _ in range(n):
    y = x @ x
host = y.cpu()  # one device-to-host copy
torch.cuda.synchronize()
m1, b1 = time.clock_gettime_ns(time.CLOCK_MONOTONIC), time.clock_gettime_ns(time.CLOCK_BOOTTIME)
ok = int(host.shape == (1024, 1024) and bool(torch.isfinite(host).all()))
if prof is not None:
    prof.__exit__(None, None, None)
    gpu = sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)
    path = os.path.join(out, "tprof.json")
    prof.export_chrome_trace(path)
    with open(path) as fh:
        ev = json.load(fh).get("traceEvents", [])
    count = {c: sum(1 for e in ev if e.get("cat") == c) for c in ("kernel", "gpu_memcpy", "cuda_runtime")}
    print(
        f"RESULT n={n} profiler_gpu_events={gpu} trace_kernels={count['kernel']} "
        f"trace_gpu_memcpy={count['gpu_memcpy']} "
        f"trace_runtime={count['cuda_runtime']}",
        flush=True,
    )
print(f"WINDOW boottime_start={b0} boottime_end={b1} monotonic_start={m0} monotonic_end={m1} ok={ok}", flush=True)
sys.exit(0 if ok else 1)

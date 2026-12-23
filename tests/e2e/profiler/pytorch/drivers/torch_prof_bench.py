# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.profiler (Kineto) scenarios T-01..T-05, T-08, T-09, T-16, T-17, T-19 in one process per config.

  python3 torch_prof_bench.py <config> [workload]
config: none | cpu | cuda | shapes | stack | memory | flops | schedule | export | toggle | memcpy | attrib
workload: train (default; transformer layer fwd+bwd+step) | tiny (500 tiny kernels per step)
Prints one line: TPROF {json} (toggle: GPU kernels in steps 0-9 "on_before", 10-19 "off", 20-29 "on_after"). Step
times are host wall times per step after warm-up (``steps_ms``, every step; a profiler control call made after a step,
such as the schedule's step(), is inside that step's time).
"""

import json
import os
import statistics
import sys
import tempfile
import time

import torch
from torch.profiler import ProfilerActivity, profile, record_function, schedule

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


def timed_steps(n, hook=None, ranges=False):
    """n timed steps; the profiler control in *hook* (schedule step, collection toggle) is inside the step's time;
    ranges: each step's launches inside a record_function range "rpo_step<i>"."""
    for i in range(n):
        a = time.perf_counter()
        if ranges:
            with record_function(f"rpo_step{i}"):
                step()
        else:
            step()
        if hook:
            hook(i)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - a) * 1e3)


def trace_events(p):
    """traceEvents of the profile's exported Chrome trace."""
    fd, f = tempfile.mkstemp(suffix=".json", dir="/dev/shm")  # nosec B108 - created exclusively, RAM-backed
    os.close(fd)
    try:
        p.export_chrome_trace(f)
        with open(f) as fh:
            return json.load(fh)["traceEvents"]
    finally:
        os.remove(f)


def kernels_per_step(ev, n):
    """([kernels of step 0 .. n-1], kernels not in any step): a kernel belongs to the step whose rpo_step<i> range holds
    the CPU event it is linked to (the launch call by correlation id, else the operator by External id)."""
    steps = []
    for e in ev:
        m = e.get("cat") == "user_annotation" and str(e.get("name", "")).startswith("rpo_step")
        if m and str(e["name"])[8:].isdigit():
            steps.append((float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0)), int(str(e["name"])[8:])))
    launch, ops = {}, {}
    for e in ev:
        a = e.get("args", {})
        if e.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in a:
            launch[a["correlation"]] = float(e["ts"])
        if e.get("cat") == "cpu_op" and "External id" in a:
            ops.setdefault(a["External id"], float(e["ts"]))
    per, unassigned = [0] * n, 0
    for e in ev:
        if e.get("cat") != "kernel":
            continue
        a = e.get("args", {})
        ts = launch.get(a.get("correlation"), ops.get(a.get("External id")))
        i = next((k for s0, s1, k in steps if ts is not None and s0 <= ts <= s1 and k < n), None)
        if i is None:
            unassigned += 1
        else:
            per[i] += 1
    return per, unassigned


def gpu_events(p):
    return sum(1 for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA)


acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
if cfg == "none":
    timed_steps(STEPS)
elif cfg in ("cpu", "cuda", "shapes", "stack", "memory", "flops"):
    kw = dict(activities=[ProfilerActivity.CPU] if cfg == "cpu" else acts)
    if cfg == "shapes":
        kw["record_shapes"] = True
    if cfg == "stack":
        kw["with_stack"] = True
    if cfg == "memory":
        kw["profile_memory"] = True
    if cfg == "flops":
        kw["with_flops"] = True
    with profile(**kw) as p:
        timed_steps(STEPS)
    out["gpu_events"] = gpu_events(p)
elif cfg == "schedule":
    sched = schedule(wait=5, warmup=2, active=5, repeat=3)
    with profile(activities=acts, schedule=sched) as p:
        timed_steps(STEPS, hook=lambda i: p.step())
    out["per_step_ms"] = [round(v, 3) for v in times]
elif cfg == "export":
    with profile(activities=acts) as p:
        timed_steps(STEPS)
    fd, f = tempfile.mkstemp(suffix=".json", dir="/dev/shm")  # nosec B108 - created exclusively, RAM-backed
    os.close(fd)
    a = time.perf_counter()
    p.export_chrome_trace(f)
    out["export_s"] = round(time.perf_counter() - a, 3)
    out["trace_mb"] = round(os.path.getsize(f) / 2**20, 2)
    out["mb_per_step"] = round(out["trace_mb"] / STEPS, 3)
    os.remove(f)
elif cfg == "toggle":
    # GPU collection off after step 9 and on again after step 19, each after a synchronize, so steps 0-9 and 20-29 are
    # fully on and 10-19 fully off; every step is a record_function range and each kernel is counted in the step whose
    # range holds the CPU launch it is correlated with
    def hook(i):
        if i in (9, 19):
            torch.cuda.synchronize()
            p.toggle_collection_dynamic(i == 19, [ProfilerActivity.CUDA])

    with profile(activities=acts) as p:
        timed_steps(30, hook=hook, ranges=True)
    out["gpu_events"] = gpu_events(p)
    per, unassigned = kernels_per_step(trace_events(p), 30)
    out["on_before"], out["off"], out["on_after"] = sum(per[:10]), sum(per[10:20]), sum(per[20:])
    out["kernels_outside_steps"] = unassigned
    out["note"] = "GPU collection off for steps 10-19 of 30"
elif cfg == "memcpy":
    h = torch.randn(1 << 20).pin_memory()
    d = torch.empty(1 << 20, device=dev)
    with profile(activities=acts) as p:
        for _ in range(200):
            d.copy_(h, non_blocking=True)
            h.copy_(d, non_blocking=True)
        torch.cuda.synchronize()
    fd, f = tempfile.mkstemp(suffix=".json", dir="/dev/shm")  # nosec B108 - created exclusively, RAM-backed
    os.close(fd)
    p.export_chrome_trace(f)
    with open(f) as fh:
        ev = json.load(fh)["traceEvents"]
    os.remove(f)
    cps = [e for e in ev if e.get("cat") == "gpu_memcpy"]
    out["copies_expected"] = 400
    out["copies_recorded"] = len(cps)
    out["bytes"] = sorted({e.get("args", {}).get("bytes") for e in cps if "args" in e}, key=str)[:4]
elif cfg == "attrib":
    with profile(activities=acts) as p:
        timed_steps(10)
    fd, f = tempfile.mkstemp(suffix=".json", dir="/dev/shm")  # nosec B108 - created exclusively, RAM-backed
    os.close(fd)
    p.export_chrome_trace(f)
    with open(f) as fh:
        ev = json.load(fh)["traceEvents"]
    os.remove(f)
    kern = [e for e in ev if e.get("cat") == "kernel"]
    ops = {e.get("args", {}).get("External id") for e in ev if e.get("cat") == "cpu_op"}
    linked = sum(1 for k in kern if k.get("args", {}).get("External id") in ops)
    out["kernels"] = len(kern)
    out["kernels_linked_to_op"] = linked
    fwd = [e for e in ev if e.get("cat") == "user_annotation" and e.get("name") in ("fwd", "bwd")]
    out["annotation_ranges"] = len(fwd)
if times:
    out["median_ms"] = round(statistics.median(times), 3)
    out["steps_ms"] = [round(v, 3) for v in times]
print("TPROF " + json.dumps(out), flush=True)

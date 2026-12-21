# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""DDP training with asynchronous checkpoints, then (optionally) a forced communication hang.

  torchrun --nproc-per-node N ckpt_hang.py <ckpt_dir> <steps> <ckpt_every> <hang_step|-1>

A 24-layer transformer encoder (d_model 2048, ~1.2 B parameters), bf16 autocast, DDP. Every <ckpt_every> steps
rank-local state is saved with torch.distributed.checkpoint.async_save (the save overlaps the next steps; the previous
save is awaited before starting a new one). At <hang_step>, rank 1 stops calling collectives (sleeps), so the others
block in all-reduce until the process-group timeout (WORKLOAD_PG_TIMEOUT_S, default 60) fires the watchdog, which dumps
the flight recorder when TORCH_NCCL_DUMP_ON_TIMEOUT=1. WORKLOAD_TPROF_WINDOW=a:b runs a torch.profiler window over steps
a..b-1 on every rank and exports rank<r>.json into WORKLOAD_TPROF_DIR.
Rank 0 prints: CKPT world=<n> steps=<s> step_ms_median=<x> ckpt_step_ms_median=<y> saves=<k> finite=<bool>
Every rank prints HANG_START rank=<r> step=<s> when the hang begins.
"""

import datetime
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn

ckpt_dir, steps, every, hang = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
local = int(os.environ.get("LOCAL_RANK", rank))
torch.cuda.set_device(local)
dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=int(os.environ.get("WORKLOAD_PG_TIMEOUT_S", "60"))))
torch.manual_seed(0)
layer = nn.TransformerEncoderLayer(2048, 16, 8192, batch_first=True, norm_first=True)
model = nn.TransformerEncoder(layer, 24).cuda()
ddp = nn.parallel.DistributedDataParallel(model, device_ids=[local])
opt = torch.optim.AdamW(ddp.parameters(), lr=1e-4)
x = torch.randn(8, 512, 2048, device="cuda")
times, ckpt_times, saves, fut, finite = [], [], 0, None, True
gloo = dist.new_group(backend="gloo")
win = (
    [int(v) for v in os.environ["WORKLOAD_TPROF_WINDOW"].split(":")]
    if os.environ.get("WORKLOAD_TPROF_WINDOW")
    else None
)
prof = None
for s in range(steps):
    if win and s == win[0]:
        acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        prof = torch.profiler.profile(activities=acts)
        prof.start()
    if win and s == win[1] and prof is not None:
        prof.stop()
        prof.export_chrome_trace(os.path.join(os.environ.get("WORKLOAD_TPROF_DIR", "."), f"rank{rank}.json"))
        prof = None
    if s == hang:
        print(f"HANG_START rank={rank} step={s}", flush=True)
        if rank == 1:
            time.sleep(3600)
    torch.cuda.synchronize()
    t = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = ddp(x).float().pow(2).mean()
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    is_ckpt = every > 0 and s > 0 and s % every == 0
    if is_ckpt:
        if fut is not None:
            fut.result()
        fut = dcp.async_save(
            {"model": model.state_dict(), "opt": opt.state_dict()},
            checkpoint_id=os.path.join(ckpt_dir, f"step{s}"),
            process_group=gloo,
        )
        saves += 1
    torch.cuda.synchronize()
    dt = 1e3 * (time.perf_counter() - t)
    finite = finite and bool(torch.isfinite(loss).item())
    if s >= 5:
        (ckpt_times if is_ckpt else times).append(dt)
if fut is not None:
    fut.result()
dist.barrier()
if rank == 0:
    ck = statistics.median(ckpt_times) if ckpt_times else float("nan")
    print(
        f"CKPT world={world} steps={steps} step_ms_median={statistics.median(times):.1f} ckpt_step_ms_median={ck:.1f} "
        f"saves={saves} finite={finite}",
        flush=True,
    )
dist.destroy_process_group()

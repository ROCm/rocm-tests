# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Synthetic multi-GPU training for the distributed cases; run with torchrun (one process per GPU).

  torchrun --nproc_per_node N ddp_bench.py [--steps 40] [--streams 1] [--tprof] [--allreduce-mb 64]

DDP on a small transformer; with --streams > 1 each step also runs that many concurrent all-reduces on separate
streams. With --tprof, torch.profiler records a 5-step window on every rank. Rank 0 prints
"DDP world=<n> step_median_ms_max_rank=<x> step_median_ms_min_rank=<y> loss=<l> tprof_gpu_events_min=<e>
measure_boot_ns=<t0>:<t1>" (CLOCK_BOOTTIME, the trace clock: the earliest start of the first timed step and the latest
end of the last over the ranks, so a case can count trace records inside the timed steps only).
"""

import argparse
import os
import statistics
import time

import torch
import torch.distributed as dist
import torch.nn as nn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--streams", type=int, default=1)
    ap.add_argument("--tprof", action="store_true")
    ap.add_argument("--allreduce-mb", type=int, default=64)
    a = ap.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    torch.manual_seed(0)
    model = nn.TransformerEncoder(nn.TransformerEncoderLayer(512, 8, 2048, batch_first=True), 4).cuda()
    ddp = nn.parallel.DistributedDataParallel(model)
    opt = torch.optim.AdamW(ddp.parameters(), 1e-4)
    x = torch.randn(8, 256, 512, device="cuda")
    streams = [torch.cuda.Stream() for _ in range(max(0, a.streams - 1))]
    bufs = [torch.ones(a.allreduce_mb << 18, device="cuda") for _ in streams]

    def step():
        opt.zero_grad(set_to_none=True)
        loss = ddp(x).float().pow(2).mean()
        loss.backward()
        for s, b in zip(streams, bufs, strict=True):
            with torch.cuda.stream(s):
                dist.all_reduce(b)
        opt.step()
        for s in streams:
            s.synchronize()
        return loss

    for _ in range(5):
        step()
    torch.cuda.synchronize()
    events = -1
    prof = None
    if a.tprof:
        from torch.profiler import ProfilerActivity, profile

        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
    ts, loss = [], None
    t0 = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    for i in range(a.steps):
        if prof is not None and i == 10:
            prof.__enter__()
        t = time.perf_counter()
        loss = step()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
        if prof is not None and i == 14:
            prof.__exit__(None, None, None)
            events = sum(1 for e in prof.events() if e.device_type.name == "CUDA")
    t1 = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    span = torch.tensor([-t0, t1], dtype=torch.int64, device="cuda")
    dist.all_reduce(span, op=dist.ReduceOp.MAX)
    med = torch.tensor([statistics.median(ts) * 1e3, float(events), float(loss)], device="cuda")
    allv = [torch.zeros_like(med) for _ in range(world)]
    dist.all_gather(allv, med)
    if rank == 0:
        ms = [float(v[0]) for v in allv]
        ev = [int(v[1]) for v in allv]
        losses = [float(v[2]) for v in allv]  # same input and replicated weights: every rank's loss is the same
        print(
            f"DDP world={world} step_median_ms_max_rank={max(ms):.3f} step_median_ms_min_rank={min(ms):.3f} "
            f"loss={float(loss):.6f} tprof_gpu_events_min={min(ev)} loss_rank_spread={max(losses) - min(losses):.3g} "
            f"measure_boot_ns={-int(span[0].item())}:{int(span[1].item())}",
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

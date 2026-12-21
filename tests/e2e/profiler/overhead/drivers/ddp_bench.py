# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Synthetic multi-GPU training for the distributed scenarios; run with torchrun (one process per GPU).

  torchrun --nproc_per_node N ddp_bench.py [--steps 40] [--streams 1] [--tprof] [--allreduce-mb 64]

DDP on a small transformer; with --streams > 1 each step also runs that many concurrent all-reduces on
separate streams. With --tprof, torch.profiler records a 5-step window (steps 10-14) on every rank. Rank 0 prints
"DDP world=<n> step_median_ms_max_rank=<x> step_median_ms_min_rank=<y> loss=<l> tprof_gpu_events_min=<e> ...
pre_ms_max_rank=<steps 0-9> win_ms_max_rank=<steps 10-14> post_ms_max_rank=<steps 18 on> <stepclock fields>" (the
slowest rank's median of each part; stepclock: the timed span, start-up and every step's time on the slowest rank). The
torch.profiler start (step 10) and stop (step 14) are inside those steps' times.
"""

import argparse
import os
import statistics
import time

import stepclock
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
        for s, b in zip(streams, bufs, strict=False):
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
    span = stepclock.Span()
    span.begin()
    for i in range(a.steps):
        t = time.perf_counter()
        if prof is not None and i == 10:
            prof.__enter__()
        loss = step()
        torch.cuda.synchronize()
        if prof is not None and i == 14:
            prof.__exit__(None, None, None)
        ts.append(time.perf_counter() - t)
    span.end()
    if prof is not None:
        # read after the loop: reading the window's results inside it is a CPU burst of hundreds of ms on a rank that
        # slows the next steps, also without a profiler
        events = sum(1 for e in prof.events() if e.device_type.name == "CUDA")

    def part(a_, b_):
        x = ts[a_:b_]
        return statistics.median(x) * 1e3 if x else 0.0

    # steps before the window (0-9), in it (10-14) and from 3 steps after it (18 on)
    med = torch.tensor(
        [statistics.median(ts) * 1e3, float(events), float(loss), part(0, 10), part(10, 15), part(18, len(ts))],
        device="cuda",
    )
    allv = [torch.zeros_like(med) for _ in range(world)]
    dist.all_gather(allv, med)
    clock = stepclock.fields(span, [x * 1e3 for x in ts], dist, torch)
    if rank == 0:
        ms = [float(v[0]) for v in allv]
        ev = [int(v[1]) for v in allv]
        losses = [float(v[2]) for v in allv]  # same input and replicated weights: every rank's loss is the same
        pre, win, post = (max(float(v[i]) for v in allv) for i in (3, 4, 5))
        print(
            f"DDP world={world} step_median_ms_max_rank={max(ms):.3f} step_median_ms_min_rank={min(ms):.3f} "
            f"loss={float(loss):.6f} tprof_gpu_events_min={min(ev)} loss_rank_spread={max(losses) - min(losses):.3g} "
            f"pre_ms_max_rank={pre:.3f} win_ms_max_rank={win:.3f} post_ms_max_rank={post:.3f} {clock}",
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

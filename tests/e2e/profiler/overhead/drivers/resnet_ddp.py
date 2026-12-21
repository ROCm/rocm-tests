# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""ResNet-50 DDP training with a CPU-heavy input pipeline (run under torchrun, one process per GPU).

  resnet_ddp.py <start_method: fork|forkserver> <tprof: 0|1> [steps]

Each data-loader worker builds a synthetic 3 x 256 x 256 uint8 image and does crop, flip and normalize
work on the CPU, so 8 workers per GPU load the CPU like an image pipeline. With tprof=1, torch.profiler
runs a schedule (skip_first 20, wait 5, warmup 2, active 5; prof.step() at the end of every step) inside the timed
steps: its warm-up starts at the end of step 24, it records steps 27-31 and stops at the end of step 31 (10 untimed
warm-up steps, so timed indices 14-21 of 60). Rank 0 prints:
  RESNET method=<m> python=<x.y> world=<n> images_per_s=<global rate> loader_wait_ms=<median per step>
      cpu_s=<CPU seconds of the whole node during the measured steps> steps=<n>
      tprof_window=<first timed index>:<last timed index> (tprof=1; the steps whose time holds the window's start,
      recording and stop) tprof_gpu_events_min=<fewest torch.profiler GPU events of a rank, -1 without tprof>
      tprof_ranks_without_gpu_events=<ranks whose window recorded no GPU event> <stepclock fields: timed span, start-up>
"""

import os
import statistics
import sys
import time

import stepclock
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torchvision

WARM = 10  # untimed warm-up steps
SKIP, WAIT, WARMUP, ACTIVE = 20, 5, 2, 5  # torch.profiler schedule: the whole window inside the timed steps


def node_cpu_s():
    with open("/proc/stat") as f:
        v = [int(x) for x in f.readline().split()[1:]]
    return (sum(v) - v[3] - v[4]) / os.sysconf("SC_CLK_TCK")


class Synthetic(torch.utils.data.Dataset):
    def __len__(self):
        return 1 << 20

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        img = torch.randint(0, 256, (3, 256, 256), dtype=torch.uint8, generator=g)
        y, x = torch.randint(0, 33, (2,), generator=g).tolist()
        img = img[:, y : y + 224, x : x + 224].float().div_(255)
        if i % 2:
            img = img.flip(2)
        img = (img - 0.45) / 0.225
        return img, i % 1000


def main():
    method, tprof = sys.argv[1], sys.argv[2] == "1"
    steps = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    mp.set_start_method(method, force=True)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    model = torch.nn.parallel.DistributedDataParallel(
        torchvision.models.resnet50().cuda().to(memory_format=torch.channels_last)
    )
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    loader = torch.utils.data.DataLoader(
        Synthetic(),
        batch_size=128,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
        multiprocessing_context=method,
    )
    prof = None
    if tprof:
        from torch.profiler import ProfilerActivity, profile, schedule

        prof = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=schedule(skip_first=SKIP, wait=WAIT, warmup=WARMUP, active=ACTIVE, repeat=1),
        )
        prof.__enter__()
    it, waits, warm = iter(loader), [], WARM
    span = stepclock.Span()
    for s in range(warm + steps):
        if s == warm:
            torch.cuda.synchronize()
            dist.barrier()
            t0, c0 = time.perf_counter(), node_cpu_s()
            span.begin()
        tw = time.perf_counter()
        x, y = next(it)
        if s >= warm:
            waits.append(1e3 * (time.perf_counter() - tw))
        x = x.cuda(non_blocking=True).to(memory_format=torch.channels_last)
        y = y.cuda(non_blocking=True)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if prof:
            prof.step()
    torch.cuda.synchronize()
    dist.barrier()
    dt, cpu = time.perf_counter() - t0, node_cpu_s() - c0
    span.end()
    clock = stepclock.fields(span, [], dist, torch)
    events = -1
    if prof:
        prof.__exit__(None, None, None)
        events = sum(1 for e in prof.events() if e.device_type.name == "CUDA")
    ev = torch.tensor([float(events)], device="cuda")
    allev = [torch.zeros_like(ev) for _ in range(world)]
    dist.all_gather(allev, ev)
    evs = [int(x.item()) for x in allev]
    # step() at the end of step s moves the schedule to step s + 1: the warm-up starts in step SKIP + WAIT - 1
    win = f"{SKIP + WAIT - 1 - warm}:{SKIP + WAIT + WARMUP + ACTIVE - 1 - warm}" if prof else "-"
    if rank == 0:
        print(
            f"RESNET method={method} python={sys.version_info.major}.{sys.version_info.minor} world={world} "
            f"images_per_s={world * 128 * steps / dt:.1f} loader_wait_ms={statistics.median(waits):.2f} "
            f"cpu_s={cpu:.1f} steps={steps} finite={torch.isfinite(loss).item()} tprof_window={win} "
            f"tprof_gpu_events_min={min(evs)} tprof_ranks_without_gpu_events={sum(1 for x in evs if x == 0)} {clock}",
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

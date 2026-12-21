# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""LLM pre-training steps with FSDP2 on every GPU (run under torchrun, one process per GPU).

  llm_fsdp.py <model> <compile: 0|1> <window: none|tprof|roctx> [steps] [seq]

bf16 causal-LM steps on synthetic tokens, global batch 16 (2 per GPU on 8 GPUs; PROFILER_TEST_FSDP_PER_GPU sets the
per-GPU batch), activation checkpointing, AdamW. The model config is read from the local Hugging Face cache only, at
PROFILER_TEST_HF_REVISION (the case passes the pinned revision; unset: as cached). The window covers steps 10-14 (timed
indices 5-9 after 5 warm-up steps): window=tprof runs a torch.profiler schedule (wait 11, warmup 1, active 4) whose
prof.step() is called at the start of every step, so its warm-up start is in step 10, its recording steps 11-14 and its
stop in step 15; window=roctx calls roctxProfilerResume at the start of step 10 and roctxProfilerPause at the start of
step 15 (for rocprofv3 --selected-regions). Step times come from host timers around each step after a device
synchronize. Rank 0 prints:
  LLM model=<m> compile=<c> window=<w> world=<n> tokens_per_s_per_gpu=<r> step_ms_median=<x> step_ms_p99=<y>
      total_ms=<sum of measured steps> win_ms=<median of steps 10-14> out_ms=<median of the other measured steps>
      pre_ms=<median of steps 5-9> post_ms=<median of steps 18 and later (3 or more after the window)>
      win_steps=<first timed index of the window>:<timed index of the step holding its stop>
      tprof_gpu_events_min=<fewest torch.profiler GPU events of a rank, -1 without the window>
      tprof_ranks_without_gpu_events=<ranks whose window recorded no GPU event>
      loss=<last loss> finite=<True|False> <stepclock fields>
The window's start and stop (ROCTx resume/pause, the torch.profiler schedule's step) are inside the step times.
"""

import ctypes
import math
import os
import sys
import time

import stepclock
import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard
from transformers import AutoConfig, AutoModelForCausalLM

WARM = 5
WIN = (10, 15)  # the window's steps: WIN[0] .. WIN[1] - 1; its stop runs at the start of step WIN[1]


def roctx():
    for name in ("librocprofiler-sdk-roctx.so.1", "librocprofiler-sdk-roctx.so"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            pass
    return None


def main():  # noqa: C901 - one training job with its window and timing
    name, comp, window = sys.argv[1], sys.argv[2] == "1", sys.argv[3]
    steps = int(sys.argv[4]) if len(sys.argv) > 4 else 30
    seq = int(sys.argv[5]) if len(sys.argv) > 5 else 8192
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(
        name, revision=os.environ.get("PROFILER_TEST_HF_REVISION") or None, local_files_only=True
    )  # nosec B615 - model config only (weights initialised), offline at the case's pinned revision
    with torch.device("cuda"):
        model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.gradient_checkpointing_enable()
    for layer in model.model.layers:
        fully_shard(layer)
    fully_shard(model)
    if comp:
        model = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    per_gpu = int(os.environ.get("PROFILER_TEST_FSDP_PER_GPU", max(1, 16 // world)))
    ids = torch.randint(0, cfg.vocab_size, (per_gpu, seq), device="cuda")
    rt = roctx() if window == "roctx" else None
    if window == "roctx" and rt is None:  # without it the window never opens and its cost would read as 0
        raise SystemExit("window=roctx: librocprofiler-sdk-roctx cannot be loaded")
    prof = None
    if window == "tprof":
        from torch.profiler import ProfilerActivity, profile, schedule

        prof = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            schedule=schedule(wait=WIN[0] + 1, warmup=1, active=WIN[1] - WIN[0] - 1, repeat=1),
        )
        prof.__enter__()
    warm, times, loss = WARM, [], None
    win_t, out_t, pre_t, post_t = [], [], [], []
    span = stepclock.Span()
    for s in range(warm + steps):
        if s == warm:
            span.begin()
        torch.cuda.synchronize()
        t = time.perf_counter()
        if rt and s == WIN[0]:
            rt.roctxProfilerResume(0)
        if rt and s == WIN[1]:
            rt.roctxProfilerPause(0)
        if prof:
            prof.step()  # at the step's start: step s runs as schedule step s + 1
        out = model(input_ids=ids, labels=ids)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        if s >= warm:
            times.append(1e3 * (time.perf_counter() - t))
            (win_t if WIN[0] <= s < WIN[1] else out_t).append(times[-1])
            if s < WIN[0]:
                pre_t.append(times[-1])
            if s >= WIN[1] + 3:
                post_t.append(times[-1])
        loss = out.loss.detach()
    span.end()
    clock = stepclock.fields(span, times, dist, torch)
    events = -1
    if prof:
        prof.__exit__(None, None, None)
        events = sum(1 for e in prof.events() if e.device_type.name == "CUDA")
    ev = torch.tensor([float(events)], device="cuda")
    allev = [torch.zeros_like(ev) for _ in range(world)]
    dist.all_gather(allev, ev)
    evs = [int(x.item()) for x in allev]
    dist.all_reduce(loss)
    total = sum(times)
    times.sort()
    med = times[len(times) // 2]
    if rank == 0:
        lv = loss.item() / world
        print(
            f"LLM model={name.replace('/', '_')} compile={int(comp)} window={window} world={world} "
            f"tokens_per_s_per_gpu={per_gpu * seq / (med / 1e3):.0f} step_ms_median={med:.1f} "
            f"step_ms_p99={times[min(len(times) - 1, int(0.99 * len(times)))]:.1f} total_ms={total:.0f} "
            f"win_ms={sorted(win_t)[len(win_t) // 2]:.1f} out_ms={sorted(out_t)[len(out_t) // 2]:.1f} "
            f"pre_ms={sorted(pre_t)[len(pre_t) // 2]:.1f} post_ms={sorted(post_t)[len(post_t) // 2]:.1f} "
            f"win_steps={WIN[0] - warm}:{WIN[1] - warm} tprof_gpu_events_min={min(evs)} "
            f"tprof_ranks_without_gpu_events={sum(1 for x in evs if x == 0)} loss={lv:.4f} "
            f"finite={math.isfinite(lv)} {clock}",
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

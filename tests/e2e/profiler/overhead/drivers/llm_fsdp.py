# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""LLM pre-training steps with FSDP2 on every GPU (run under torchrun, one process per GPU).

  llm_fsdp.py <model> <compile: 0|1> <window: none|tprof|roctx> [steps] [seq]

bf16 causal-LM steps on synthetic tokens, global batch 16 (2 per GPU on 8 GPUs; PROFILER_TEST_FSDP_PER_GPU sets the
per-GPU batch), activation checkpointing, AdamW. window=tprof runs a torch.profiler schedule (wait 5, warmup 2,
active 5: steps 7-11); window=roctx calls roctxProfilerResume before step 7 and roctxProfilerPause after step 11
(for rocprofv3 --selected-regions), the same steps. Step times come from host timers around each step after a
device synchronize. Rank 0 prints:
  LLM model=<m> compile=<c> window=<w> world=<n> tokens_per_s_per_gpu=<r> step_ms_median=<x> step_ms_p99=<y>
      total_ms=<sum of measured steps> win_ms=<median of steps 7-11> out_ms=<median of the other measured steps>
      pre_ms=<median of steps 5-6> post_ms=<median of steps 15 and later (3 or more after the window)>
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
    cfg = AutoConfig.from_pretrained(name)  # nosec B615 - model config only (weights initialised)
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
            schedule=schedule(wait=5, warmup=2, active=5, repeat=1),
        )
        prof.__enter__()
    warm, times, loss = 5, [], None
    win_t, out_t, pre_t, post_t = [], [], [], []
    span = stepclock.Span()
    for s in range(warm + steps):
        if s == warm:
            span.begin()
        torch.cuda.synchronize()
        t = time.perf_counter()
        if rt and s == 7:
            rt.roctxProfilerResume(0)
        if rt and s == 12:
            rt.roctxProfilerPause(0)
        out = model(input_ids=ids, labels=ids)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if prof:
            prof.step()
        torch.cuda.synchronize()
        if s >= warm:
            times.append(1e3 * (time.perf_counter() - t))
            (win_t if 7 <= s <= 11 else out_t).append(times[-1])
            if s < 7:
                pre_t.append(times[-1])
            if s >= 15:
                post_t.append(times[-1])
        loss = out.loss.detach()
    span.end()
    clock = stepclock.fields(span, times, dist, torch)
    if prof:
        prof.__exit__(None, None, None)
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
            f"loss={lv:.4f} finite={math.isfinite(lv)} {clock}",
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

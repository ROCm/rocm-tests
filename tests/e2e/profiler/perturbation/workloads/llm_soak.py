# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Long FSDP2 pre-training run with periodic profiling windows (run under torchrun, one process per GPU).

  llm_soak.py <model> <duration_s> <window_every> [seq]

The model is built from its Hugging Face config (bf16, activation checkpointing, synthetic tokens, global batch 16),
read from the local Hugging Face cache only at PROFILER_TEST_HF_REVISION (pinned by the case; unset: as cached).
Runs until <duration_s> has passed. In every period of <window_every> steps (from step 50): a torch.profiler window over
5 steps at offset 0 (rank 0 exports it into WORKLOAD_TPROF_DIR, the file size is recorded, then the file is deleted
except the first), and a ROCTx window (roctxProfilerResume/Pause, for rocprofv3 --selected-regions) over 5 steps at
offset window_every/2. Rank 0 prints per window, 60 steps after it ends:
  WIN k=<i> kind=<tprof|roctx> step=<s> pre_ms=<median of the 40 steps before> in_ms=<median inside>
      post_ms=<median of steps end+3..end+50> (pre and post skip steps inside other windows) rss_mb=<rank 0 host RSS>
      gpu_reserved_mb=<rank 0> trace_bytes=<tprof> in_steps=<the 5 window steps> post_steps=<the 10 steps after>
(the window's start and stop are inside its first and last step's time; the torch.profiler trace export is not)
and at the end:
  SOAK steps=<n> seconds=<s> windows=<w> first_hour_ms=<median outside windows, first hour after warm-up>
      last_hour_ms=<same, last hour, only steps after the first hour: nan when the run is too short for both>
      span_s=<seconds from the first to the last step counted> loss=<l> finite=<bool>
"""

import ctypes
import math
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist
from torch.distributed.fsdp import fully_shard
from transformers import AutoConfig, AutoModelForCausalLM


def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) // 1024
    return -1


def roctx():
    for lib in ("librocprofiler-sdk-roctx.so.1", "librocprofiler-sdk-roctx.so"):
        try:
            return ctypes.CDLL(lib)
        except OSError:
            pass
    raise SystemExit("librocprofiler-sdk-roctx cannot be loaded: no ROCTx windows")  # their cost would read as 0


def outside_median(times, kinds, a, b):
    return statistics.median([m for m, kd in zip(times[a:b], kinds[a:b], strict=True) if not kd] or [float("nan")])


def main():  # noqa: C901 - one training loop with its window bookkeeping
    name, duration, every = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
    seq = int(sys.argv[4]) if len(sys.argv) > 4 else 8192
    out_dir = os.environ.get("WORKLOAD_TPROF_DIR", ".")
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    torch.manual_seed(0)
    cfg = AutoConfig.from_pretrained(
        name, revision=os.environ.get("PROFILER_TEST_HF_REVISION") or None, local_files_only=True
    )  # nosec B615 - the model config only, offline at the case's pinned revision
    with torch.device("cuda"):
        model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.gradient_checkpointing_enable()
    for layer in model.model.layers:
        fully_shard(layer)
    fully_shard(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
    per_gpu = max(1, 16 // world)
    ids = torch.randint(0, cfg.vocab_size, (per_gpu, seq), device="cuda")
    rt = roctx()
    rt.roctxProfilerPause(0)
    t_start = time.time()
    times, stamps, kinds = [], [], []  # per step: ms, wall time, window kind or ""
    pending, windows, prof, wk, loss, s = [], 0, None, 0, None, 0
    stop = torch.zeros(1, device="cuda")
    half = every // 2
    while True:
        off = (s - 50) % every if s >= 50 else -1
        kind = "tprof" if 0 <= off < 5 else ("roctx" if half <= off < half + 5 else "")
        torch.cuda.synchronize()
        t = time.perf_counter()
        if off == 0:
            acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            prof = torch.profiler.profile(activities=acts)
            prof.start()
        if off == half:
            rt.roctxProfilerResume(0)
        out = model(input_ids=ids, labels=ids)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if off == 4 and prof is not None:
            prof.stop()
        if off == half + 4:
            rt.roctxProfilerPause(0)
        torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - t))
        stamps.append(time.time())
        kinds.append(kind)
        loss = out.loss.detach()
        tb = -1
        if off == 4 and prof is not None:
            tb = 0
            if rank == 0:
                fn = os.path.join(out_dir, f"win{wk}_rank0.json")
                prof.export_chrome_trace(fn)
                tb = os.path.getsize(fn)
                if wk > 0:
                    os.remove(fn)
            prof = None
        if off in (4, half + 4):
            pending.append((wk, kind, s, tb))
            wk += 1
        for p in list(pending):
            k, kd, end, b = p
            if s == end + 60:
                pre = outside_median(times, kinds, end - 44, end - 4)
                inn = statistics.median(times[end - 4 : end + 1])
                post = outside_median(times, kinds, end + 3, end + 51)
                if rank == 0:
                    print(
                        f"WIN k={k} kind={kd} step={end - 4} pre_ms={pre:.1f} in_ms={inn:.1f} post_ms={post:.1f} "
                        f"rss_mb={rss_mb()} gpu_reserved_mb={torch.cuda.memory_reserved() // 2**20} trace_bytes={b} "
                        f"in_steps={','.join(f'{v:.1f}' for v in times[end - 4 : end + 1])} "
                        f"post_steps={','.join(f'{v:.1f}' for v in times[end + 1 : end + 11])}",
                        flush=True,
                    )
                pending.remove(p)
                windows += 1
        s += 1
        if s % 20 == 0:
            stop.fill_(1.0 if time.time() - t_start >= duration and not pending and prof is None else 0.0)
            dist.all_reduce(stop, op=dist.ReduceOp.MIN)
            if stop.item() == 1.0:
                break
    dist.all_reduce(loss)
    if rank == 0:
        outside = [(st, ms) for st, ms, kd in zip(stamps[20:], times[20:], kinds[20:], strict=True) if not kd]
        t0, t1 = outside[0][0], outside[-1][0]
        first = [ms for st, ms in outside if st - t0 <= 3600]
        last = [ms for st, ms in outside if t1 - st <= 3600 and st - t0 > 3600]
        lv = loss.item() / world
        last_ms = statistics.median(last) if last else float("nan")
        print(
            f"SOAK steps={s} seconds={time.time() - t_start:.0f} windows={windows} "
            f"first_hour_ms={statistics.median(first):.1f} last_hour_ms={last_ms:.1f} span_s={t1 - t0:.0f} "
            f"loss={lv:.4f} finite={math.isfinite(lv)}",
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

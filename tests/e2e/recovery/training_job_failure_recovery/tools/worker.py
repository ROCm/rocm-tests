#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""GPU side of the training-job failure recovery suite.

Each mode runs in its own process so that suite.py can check what the
process leaves behind after it exits or is killed.

  info      print the PCI address of every visible GPU
  job       deterministic training job plus a large buffer checked against a checksum
  oom       training step, then one allocation larger than free VRAM
  stall     DDP training where one rank stops launching work but stays alive
  fragment  fill VRAM with small blocks, free every other one, ask for one big buffer
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch

GIB = 2**30
PATTERN_MOD = 251


def write_json(path: str | None, payload: dict) -> None:
    if not path:
        return
    tmp = Path(path + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def bdf(index: int) -> str:
    props = torch.cuda.get_device_properties(index)
    return f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"


def dist_env() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_GPU", os.environ.get("LOCAL_RANK", 0)))
    return rank, world, local


def init_dist(rank: int, world: int, local: int, timeout_sec: float) -> None:
    torch.distributed.init_process_group(
        "nccl",
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=timeout_sec),
        device_id=torch.device("cuda", local),
    )


def build_model(seed: int) -> torch.nn.Module:
    gen = torch.Generator().manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(1024, 4096),
        torch.nn.ReLU(),
        torch.nn.Linear(4096, 1024),
    )
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=gen) * 0.02)
    return model


def batch(seed: int, rank: int, step: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed * 100_003 + rank * 1_009 + step)
    x = torch.randn(256, 1024, generator=gen)
    y = torch.randn(256, 1024, generator=gen)
    return x.to(device), y.to(device)


def weights_digest(model: torch.nn.Module) -> tuple[str, float]:
    sha = hashlib.sha256()
    total = 0.0
    for param in model.parameters():
        data = param.detach().float().cpu().contiguous()
        sha.update(data.numpy().tobytes())
        total += float(data.double().abs().sum())
    return sha.hexdigest(), total


def buffer_check(nbytes: int, device: torch.device) -> dict:
    """Fill nbytes of int32 with i % 251 on the GPU and compare the sum to the closed form."""
    count = nbytes // 4
    if count <= 0:
        return {"bytes": 0, "ok": True}
    buf = torch.empty(count, dtype=torch.int32, device=device)
    # Work in chunks: a whole-buffer int64 temporary would need twice the buffer size.
    # Each chunk's int64 temporary (8 bytes per element) uses at most a quarter of what is left.
    left, _ = torch.cuda.mem_get_info(device)
    chunk = max(1 << 16, min(1 << 28, left // 32))
    for start in range(0, count, chunk):
        end = min(start + chunk, count)
        torch.remainder(torch.arange(start, end, dtype=torch.int64, device=device), PATTERN_MOD, out=buf[start:end])
    got = sum(int(buf[s : s + chunk].sum(dtype=torch.int64).item()) for s in range(0, count, chunk))
    full, rest = divmod(count, PATTERN_MOD)
    expected = full * (PATTERN_MOD * (PATTERN_MOD - 1) // 2) + rest * (rest - 1) // 2
    del buf
    torch.cuda.synchronize(device)
    return {"bytes": count * 4, "ok": got == expected, "sum": got, "expected": expected}


def mode_info(_args: argparse.Namespace) -> int:
    devices = [{"index": i, "bdf": bdf(i)} for i in range(torch.cuda.device_count())]
    print(json.dumps({"devices": devices}))
    return 0


def mode_job(args: argparse.Namespace) -> int:
    rank, world, local = dist_env()
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if world > 1:
        init_dist(rank, world, local, args.pg_timeout)
    started = time.time()

    free, total = torch.cuda.mem_get_info(device)
    alloc_bytes = args.alloc_bytes or int(free * args.alloc_frac)
    buffer = buffer_check(alloc_bytes, device)
    torch.cuda.empty_cache()

    allreduce_ok = True
    if world > 1:
        probe = torch.full((1 << 20,), float(rank + 1), device=device)
        torch.distributed.all_reduce(probe)
        allreduce_ok = bool((probe == world * (world + 1) / 2).all().item())

    model = build_model(args.seed).to(device)
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local])
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    losses = []
    for step in range(args.steps):
        x, y = batch(args.seed, rank, step, device)
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    core = model.module if world > 1 else model
    sha, checksum = weights_digest(core)
    if world > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    if rank == 0:
        if args.state:
            torch.save({k: v.detach().cpu() for k, v in core.state_dict().items()}, args.state)
        write_json(
            args.result,
            {
                "mode": "job",
                "world": world,
                "bdf": bdf(local),
                "free_bytes_at_start": free,
                "total_bytes": total,
                "buffer": buffer,
                "allreduce_ok": allreduce_ok,
                "losses": losses,
                "weights_sha256": sha,
                "weights_checksum": checksum,
                "seconds": time.time() - started,
            },
        )
    print(f"rank {rank}: job done buffer_ok={buffer['ok']} allreduce_ok={allreduce_ok} sha={sha[:16]}", flush=True)
    return 0 if buffer["ok"] and allreduce_ok else 1


def mode_oom(args: argparse.Namespace) -> int:
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    model = build_model(args.seed).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    x, y = batch(args.seed, 0, 0, device)
    loss = torch.nn.functional.mse_loss(model(x), y)
    loss.backward()
    opt.step()
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    request = free + int(args.oom_extra_gib * GIB)
    result = {"mode": "oom", "bdf": bdf(0), "free_bytes": free, "total_bytes": total, "request_bytes": request}
    try:
        activations = torch.empty(request // 4, dtype=torch.float32, device=device)
    except torch.OutOfMemoryError as exc:
        result.update(oom_raised=True, message=str(exc).splitlines()[0])
        write_json(args.result, result)
        print(f"training step OOM as expected: {result['message'][:160]}", flush=True)
        # The job dies the way a real training script does: the error is not caught.
        raise
    del activations
    result.update(oom_raised=False, message="allocation larger than free VRAM succeeded")
    write_json(args.result, result)
    print("FAIL: allocation larger than free VRAM did not raise OutOfMemoryError", flush=True)
    return 0


def mode_stall(args: argparse.Namespace) -> int:
    rank, world, local = dist_env()
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    init_dist(rank, world, local, args.pg_timeout)
    model = torch.nn.parallel.DistributedDataParallel(build_model(args.seed).to(device), device_ids=[local])
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    result_path = f"{args.result}.rank{rank}"
    step = 0
    try:
        while True:
            if rank == args.stall_rank and step == args.stall_after:
                write_json(result_path, {"rank": rank, "stalled_at_step": step, "stalled_at": time.time()})
                print(f"rank {rank}: stopped launching work at step {step}; staying alive", flush=True)
                while True:
                    time.sleep(1)
            x, y = batch(args.seed, rank, step, device)
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(x), y)
            loss.backward()
            opt.step()
            loss.item()
            step += 1
    except Exception as exc:
        failed_at = time.time()
        destroyed = True
        try:
            torch.distributed.destroy_process_group()
        except Exception:
            destroyed = False
        write_json(
            result_path,
            {
                "rank": rank,
                "steps_done": step,
                "error_type": f"{type(exc).__module__}.{type(exc).__name__}",
                "message": str(exc)[:500],
                "failed_at": failed_at,
                "destroyed_process_group": destroyed,
            },
        )
        print(f"rank {rank}: left the collective after step {step}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
        return 3


def largest_free_hole() -> int:
    largest = 0
    for segment in torch.cuda.memory_snapshot():
        for block in segment.get("blocks", []):
            if block.get("state") == "inactive":
                largest = max(largest, int(block.get("size", 0)))
    return largest


def mode_fragment(args: argparse.Namespace) -> int:
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    block = args.block_kib * 1024
    free_start, total = torch.cuda.mem_get_info(device)
    count = int(free_start * args.fill / block)
    blocks: list[torch.Tensor | None] = [
        torch.empty(block // 4, dtype=torch.float32, device=device) for _ in range(count)
    ]
    torch.cuda.synchronize(device)
    for i in range(0, count, 2):
        blocks[i] = None
    reserved = torch.cuda.memory_reserved(device)
    allocated = torch.cuda.memory_allocated(device)
    cached_free = reserved - allocated
    device_free, _ = torch.cuda.mem_get_info(device)
    hole = largest_free_hole()
    segments = int(torch.cuda.memory_stats(device).get("segment.all.current", 0))
    request = device_free + cached_free // 2
    result = {
        "mode": "fragment",
        "bdf": bdf(0),
        "alloc_conf": os.environ.get("PYTORCH_HIP_ALLOC_CONF") or os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "release": args.release,
        "block_bytes": block,
        "blocks": count,
        "segments": segments,
        "total_bytes": total,
        "free_bytes_at_start": free_start,
        "reserved_bytes": reserved,
        "allocated_bytes": allocated,
        "cached_free_bytes": cached_free,
        "device_free_bytes": device_free,
        "largest_hole_bytes": hole,
        "request_bytes": request,
    }
    try:
        big = torch.empty(request // 4, dtype=torch.float32, device=device)
        del big
        result.update(oom_raised=False)
    except torch.OutOfMemoryError as exc:
        result.update(oom_raised=True, message=str(exc).splitlines()[0])
    result["reserved_after_oom_bytes"] = torch.cuda.memory_reserved(device)
    torch.cuda.empty_cache()
    result["reserved_after_empty_cache_with_blocks_held_bytes"] = torch.cuda.memory_reserved(device)
    if args.release == "exit":
        write_json(args.result, result)
        print(f"fragment: oom_raised={result['oom_raised']}; exiting with the blocks still held", flush=True)
        return 0
    blocks = []
    torch.cuda.empty_cache()
    result["reserved_after_release_bytes"] = torch.cuda.memory_reserved(device)
    result["device_free_after_release_bytes"] = torch.cuda.mem_get_info(device)[0]
    write_json(args.result, result)
    print(
        f"fragment: oom_raised={result['oom_raised']} reserved after empty_cache "
        f"{result['reserved_after_release_bytes'] / GIB:.2f} GiB",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("info", "job", "oom", "stall", "fragment"))
    parser.add_argument("--result")
    parser.add_argument("--state")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--alloc-frac", type=float, default=0.0)
    parser.add_argument("--alloc-bytes", type=int, default=0)
    parser.add_argument("--pg-timeout", type=float, default=30.0)
    parser.add_argument("--oom-extra-gib", type=float, default=1.0)
    parser.add_argument("--stall-rank", type=int, default=-1)
    parser.add_argument("--stall-after", type=int, default=10)
    parser.add_argument("--fill", type=float, default=0.90)
    parser.add_argument("--block-kib", type=int, default=4096)
    parser.add_argument("--release", choices=("empty_cache", "exit"), default="empty_cache")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        print("FAIL: no HIP device visible to PyTorch", flush=True)
        return 1
    return {
        "info": mode_info,
        "job": mode_job,
        "oom": mode_oom,
        "stall": mode_stall,
        "fragment": mode_fragment,
    }[
        args.mode
    ](args)


if __name__ == "__main__":
    sys.exit(main())

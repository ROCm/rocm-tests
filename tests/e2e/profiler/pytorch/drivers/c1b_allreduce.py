# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""All-reduce bus bandwidth per message size, one process per GPU (run under torchrun).

TOGGLE=1 pauses and resumes the profiler every 10 iterations through the SDK's roctxProfilerPause and
roctxProfilerResume (meant for rocprofv3 --selected-regions).
"""

import ctypes
import glob
import os
import sys
import time

import torch
import torch.distributed as dist

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("nccl")
warmup, iters = 10, int(os.environ.get("ITERS", "50"))

roctx = None
if os.environ.get("TOGGLE") == "1":
    # the ROCTx library of the ROCm build under test only (ROCM_PATH): another install's library is not registered
    # with the SDK that collects
    root = os.environ.get("ROCM_PATH", "")
    cands = sorted(glob.glob(f"{root}/lib/librocprofiler-sdk-roctx.so*")) if root else []
    if not cands:
        print(f"C1B toggle library_missing=no librocprofiler-sdk-roctx.so* in {root or '$ROCM_PATH (not set)'}/lib")
        sys.exit(3)
    roctx = ctypes.CDLL(cands[0])
    if rank == 0:
        print(f"C1B toggle library={cands[0]}", flush=True)

sizes = [2**k for k in range(17, 28, 2)]  # 128 KB .. 128 MB
for nbytes in sizes:
    x = torch.ones(nbytes // 4, dtype=torch.float32, device="cuda")
    for _ in range(warmup):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter()
    for i in range(iters):
        if roctx is not None and i % 10 == 0:
            (roctx.roctxProfilerResume if (i // 10) % 2 == 0 else roctx.roctxProfilerPause)(0)
        dist.all_reduce(x)
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    t = torch.tensor([dt], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    if rank == 0:
        busbw = 2 * (world - 1) / world * nbytes / t.item() / 1e9
        print(f"C1B size={nbytes} time_us={t.item() * 1e6:.1f} busbw={busbw:.2f}", flush=True)
dist.destroy_process_group()

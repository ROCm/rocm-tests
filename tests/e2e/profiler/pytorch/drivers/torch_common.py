# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared pieces of the PyTorch workloads: a Triton kernel with a set run time.

spin_kernel(): the @triton.jit kernel `spin` (each workgroup iterates v = v * 0.5 + 1.0 on its element; 2.0 is a fixed
point, so the buffer stays 2.0). spin_iters_for(ms, grid): iterations for about `ms` milliseconds with `grid`
workgroups. spin_launch(n, grid, stream): one launch, its buffer kept alive. spin_ms(ms, grid, stream): calibrated
launch, returns the buffer.
"""

import time

import torch

DEV = "cuda"
_spin = {}
_keep = []


def spin_kernel():
    if "k" not in _spin:
        import triton
        import triton.language as tl

        @triton.jit
        def spin(x, n):
            pid = tl.program_id(0)
            v = tl.load(x + pid)
            for _ in range(n):
                v = v * 0.5 + 1.0
            tl.store(x + pid, v)

        _spin["k"] = spin
    return _spin["k"]


def spin_iters_for(ms, grid=8):
    k = spin_kernel()
    buf = torch.full((max(grid, 1024),), 2.0, device=DEV)
    k[(grid,)](buf, 1000)
    torch.cuda.synchronize()
    n = 100000
    while True:
        k[(grid,)](buf, n)  # Triton specializes integer arguments (== 1, divisible by 16): compile outside the timing
        torch.cuda.synchronize()
        t = time.perf_counter()
        k[(grid,)](buf, n)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t) * 1e3
        if dt > 20 or n > 1 << 30:
            break
        n *= 4
    return max(1, int(n * ms / dt))


def spin_launch(n, grid=8, stream=None):
    with torch.cuda.stream(stream or torch.cuda.current_stream()):
        buf = torch.full((max(grid, 1024),), 2.0, device=DEV)
        spin_kernel()[(grid,)](buf, n)
    _keep.append(buf)
    return buf


def spin_ms(ms, grid=1, stream=None):
    key = ("per_ms", grid)
    if key not in _spin:
        _spin[key] = spin_iters_for(1000, grid) / 1000.0
    return spin_launch(max(1, int(_spin[key] * ms)), grid, stream)

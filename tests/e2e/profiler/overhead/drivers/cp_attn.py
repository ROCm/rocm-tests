# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Long-context training with all-gather context parallelism over all ranks.

  torchrun --nproc-per-node N cp_attn.py <seq_len> <steps> [layers]

Qwen2-7B layer shape (hidden 3584, 28 query heads, 4 KV heads, SwiGLU 18944, RMSNorm), default 4 layers, bf16
autocast, activation checkpointing per layer. The sequence is cut into 2N chunks; rank r holds chunks r and 2N-1-r
(load balance). Per layer every rank all-gathers K and V (autograd all_gather) and attends each of its query
chunks to the keys up to that chunk's end with a lower-right causal bias (no materialized mask). Gradients of the
replicated weights are all-reduced. PROFILER_TEST_WINDOW=tprof:a:b or roctx:a:b as in moe_ep.py.
Rank 0 prints: CP world=<n> seq=<s> layers=<L> tokens_per_s=<t> step_ms_median=<x> total_ms=<y> win_ms=<steps 10-11>
out_ms=<other steps> pre_ms=<steps 5-9> post_ms=<steps 15 and later> loss=<l> finite=<bool> export_s=<trace export>
<stepclock fields> (window start and stop inside their steps' times, the trace export not)
"""

import ctypes
import os
import statistics
import sys
import time

import stepclock
import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dnf
import torch.nn as nn
from torch.nn.attention.bias import causal_lower_right
import torch.nn.functional as F  # noqa: N812 - PyTorch convention
from torch.utils.checkpoint import checkpoint

seq, steps = int(sys.argv[1]), int(sys.argv[2])
L = int(sys.argv[3]) if len(sys.argv) > 3 else 4
rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
dist.init_process_group("nccl")
D, HQ, HK, FF = 3584, 28, 4, 18944
HD = D // HQ
C = seq // (2 * world)
mine = (rank, 2 * world - 1 - rank)
torch.manual_seed(0)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(D), nn.RMSNorm(D)
        self.q, self.kv, self.o = nn.Linear(D, D), nn.Linear(D, 2 * HK * HD), nn.Linear(D, D, bias=False)
        self.gu, self.down = nn.Linear(D, 2 * FF, bias=False), nn.Linear(FF, D, bias=False)

    def attn(self, x):
        h = self.n1(x)
        q = self.q(h).view(1, 2 * C, HQ, HD).transpose(1, 2)
        k, v = self.kv(h).view(1, 2 * C, 2, HK, HD).permute(2, 0, 3, 1, 4)
        ks, vs = dnf.all_gather(k.contiguous()), dnf.all_gather(v.contiguous())
        chunks_k = [None] * (2 * world)
        chunks_v = [None] * (2 * world)
        for r in range(world):
            for j, c in enumerate((r, 2 * world - 1 - r)):
                chunks_k[c] = ks[r][:, :, j * C : (j + 1) * C]
                chunks_v[c] = vs[r][:, :, j * C : (j + 1) * C]
        outs = []
        for j, c in enumerate(mine):
            kk, vv = torch.cat(chunks_k[: c + 1], 2), torch.cat(chunks_v[: c + 1], 2)
            outs.append(
                F.scaled_dot_product_attention(
                    q[:, :, j * C : (j + 1) * C], kk, vv, attn_mask=causal_lower_right(C, (c + 1) * C), enable_gqa=True
                )
            )
        return x + self.o(torch.cat(outs, 2).transpose(1, 2).reshape(1, 2 * C, D))

    def forward(self, x):
        x = self.attn(x)
        g, u = self.gu(self.n2(x)).chunk(2, -1)
        return x + self.down(F.silu(g) * u)


blocks = nn.ModuleList([Block() for _ in range(L)]).cuda()
for p in blocks.parameters():
    dist.broadcast(p.data, 0)
opt = torch.optim.AdamW(blocks.parameters(), lr=1e-5)
x0 = torch.randn(1, 2 * C, D, device="cuda")
win = os.environ.get("PROFILER_TEST_WINDOW", "")
kind, a, b = (win.split(":")[0], int(win.split(":")[1]), int(win.split(":")[2])) if win else ("", -1, -1)
roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so.1") if kind == "roctx" else None
if roctx:
    roctx.roctxProfilerPause(0)
win_t, out_t, pre_t, post_t = [], [], [], []
prof, times, finite, loss = None, [], True, None
span, export_s = stepclock.Span(), 0.0
for s in range(steps):
    if s == 5:
        span.begin()
    torch.cuda.synchronize()
    t = time.perf_counter()
    if s == a:
        if kind == "tprof":
            prof = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            )
            prof.start()
        elif roctx:
            roctx.roctxProfilerResume(0)
    if s == b:
        if prof is not None:
            prof.stop()
            te = time.perf_counter()
            prof.export_chrome_trace(os.path.join(os.environ.get("PROFILER_TEST_TPROF_DIR", "."), f"rank{rank}.json"))
            export_s = time.perf_counter() - te
            t += export_s  # trace export is reported apart, not in the step time
            prof = None
        elif roctx:
            roctx.roctxProfilerPause(0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x = x0
        for blk in blocks:
            x = checkpoint(blk, x, use_reentrant=False)
        loss = x.float().pow(2).mean()
    loss.backward()
    for p in blocks.parameters():
        dist.all_reduce(p.grad)
        p.grad /= world
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    finite = finite and bool(torch.isfinite(loss).item())
    if s >= 5:
        times.append(1e3 * (time.perf_counter() - t))
        (win_t if 10 <= s < 12 else out_t).append(times[-1])
        (pre_t if s < 10 else post_t if s >= 15 else []).append(times[-1])
span.end()
clock = stepclock.fields(span, times, dist, torch)
if rank == 0:
    m = statistics.median(times)
    print(
        f"CP world={world} seq={seq} layers={L} tokens_per_s={seq / (m / 1e3):.0f} step_ms_median={m:.1f} "
        f"total_ms={sum(times):.0f} win_ms={statistics.median(win_t):.1f} out_ms={statistics.median(out_t):.1f} "
        f"pre_ms={statistics.median(pre_t):.1f} post_ms={statistics.median(post_t):.1f} loss={loss.item():.6f} "
        f"finite={finite} export_s={export_s:.3f} {clock}",
        flush=True,
    )
dist.destroy_process_group()

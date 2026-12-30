# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Mixture-of-experts training with expert parallelism over all ranks (Qwen3-30B-A3B layer shape).

  torchrun --nproc-per-node N moe_ep.py <steps> [layers]

Per layer: attention (SDPA, 32 heads) and an MoE block with 128 experts of width 768, top-8 routing, hidden 2048.
Experts are split evenly over the ranks; tokens go to their experts with variable-size all-to-all
(torch.distributed.nn.functional.all_to_all_single, autograd) and come back the same way. Dense gradients are
all-reduced. 2 x 4096 tokens per rank, bf16 autocast. PROFILER_TEST_WINDOW=tprof:a:b runs a torch.profiler window
over steps a..b-1 (exported to PROFILER_TEST_TPROF_DIR/rank<r>.json); PROFILER_TEST_WINDOW=roctx:a:b pauses
rocprofv3 (roctxProfilerPause) outside it.
Rank 0 prints: MOE world=<n> experts=128 topk=8 tokens_per_s_per_gpu=<t> step_ms_median=<x> a2a_ms_median=<y>
total_ms=<sum of steps after warm-up> win_ms=<median of steps 20-24> out_ms=<median of the others>
pre_ms=<steps before> post_ms=<steps 28 and later>
loss0=<first step's loss> loss=<last loss> finite=<bool> export_s=<torch.profiler trace export> <stepclock fields>
(the window's start and stop are inside the times of the steps where they happen; the trace export is not)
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
import torch.nn.functional as F  # noqa: N812 - PyTorch convention

steps = int(sys.argv[1])
L = int(sys.argv[2]) if len(sys.argv) > 2 else 8
rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
dist.init_process_group("nccl")
D, E, K, FF, H, B, T = 2048, 128, 8, 768, 32, 2, 4096
assert E % world == 0
EL = E // world
torch.manual_seed(1234)
a2a_ms = []


class MoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.router = nn.Linear(D, E, bias=False)
        g = torch.Generator().manual_seed(1000 + rank)
        self.w1 = nn.Parameter(torch.randn(EL, D, FF, generator=g) * D**-0.5)
        self.w2 = nn.Parameter(torch.randn(EL, FF, D, generator=g) * FF**-0.5)

    def forward(self, x):
        x = x.to(torch.bfloat16)
        n = x.shape[0]
        w, idx = torch.topk(F.softmax(self.router(x).float(), -1), K, -1)
        w = (w / w.sum(-1, keepdim=True)).to(x.dtype)
        flat = idx.reshape(-1)
        order = torch.argsort(flat)
        tok = (torch.arange(n, device=x.device).repeat_interleave(K))[order]
        send_counts = torch.bincount(flat // EL, minlength=world)
        recv_counts = torch.empty_like(send_counts)
        dist.all_to_all_single(recv_counts, send_counts)
        sc, rc = send_counts.tolist(), recv_counts.tolist()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        sent = x[tok]
        recv = dnf.all_to_all_single(torch.empty(sum(rc), D, device=x.device, dtype=x.dtype), sent, rc, sc)
        sent_e = flat[order] % EL
        recv_e = torch.empty(sum(rc), device=x.device, dtype=sent_e.dtype)
        dist.all_to_all_single(recv_e, sent_e, rc, sc)
        e1.record()
        out = torch.empty_like(recv)
        for e in range(EL):
            m = recv_e == e
            if m.any():
                out[m] = F.silu(recv[m] @ self.w1[e].to(x.dtype)) @ self.w2[e].to(x.dtype)
        e2, e3 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e2.record()
        back = dnf.all_to_all_single(torch.empty(sum(sc), D, device=x.device, dtype=x.dtype), out, sc, rc)
        e3.record()
        y = torch.zeros_like(x)
        y.index_add_(0, tok, back * w.reshape(-1)[order].unsqueeze(-1))
        a2a_ms.append((e0, e1))
        a2a_ms.append((e2, e3))
        return y


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv, self.o = nn.Linear(D, 3 * D, bias=False), nn.Linear(D, D, bias=False)
        self.moe = MoE()

    def forward(self, x):
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
        return x + self.moe(self.n2(x).reshape(B * T, D)).view(B, T, D)


model = nn.Sequential(*[Block() for _ in range(L)]).cuda()
dense = [p for n_, p in model.named_parameters() if ".w1" not in n_ and ".w2" not in n_]
for p in dense:
    dist.broadcast(p.data, 0)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
x = torch.randn(B, T, D, device="cuda")
win = os.environ.get("PROFILER_TEST_WINDOW", "")
kind, a, b = (win.split(":")[0], int(win.split(":")[1]), int(win.split(":")[2])) if win else ("", -1, -1)
roctx = ctypes.CDLL("librocprofiler-sdk-roctx.so.1") if kind == "roctx" else None
if roctx:
    roctx.roctxProfilerPause(0)
win_t, out_t, pre_t, post_t = [], [], [], []
prof, times, per_step_a2a, finite, loss, loss0 = None, [], [], True, None, None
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
    a2a_ms.clear()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = model(x).float().pow(2).mean()
    loss.backward()
    for p in dense:
        dist.all_reduce(p.grad)
        p.grad /= world
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    finite = finite and bool(torch.isfinite(loss).item())
    if s == 0:
        loss0 = loss.item()
    if s >= 5:
        times.append(1e3 * (time.perf_counter() - t))
        (win_t if 20 <= s < 25 else out_t).append(times[-1])
        (pre_t if s < 20 else post_t if s >= 28 else []).append(times[-1])
        per_step_a2a.append(sum(e0.elapsed_time(e1) for e0, e1 in a2a_ms))
span.end()
clock = stepclock.fields(span, times, dist, torch)
if rank == 0:
    m = statistics.median(times)
    print(
        f"MOE world={world} layers={L} experts={E} topk={K} tokens_per_s_per_gpu={B * T / (m / 1e3):.0f} "
        f"step_ms_median={m:.1f} a2a_ms_median={statistics.median(per_step_a2a):.1f} total_ms={sum(times):.0f} "
        f"win_ms={statistics.median(win_t):.1f} out_ms={statistics.median(out_t):.1f} "
        f"pre_ms={statistics.median(pre_t):.1f} post_ms={statistics.median(post_t):.1f} loss0={loss0:.7f} "
        f"loss={loss.item():.5f} finite={finite} export_s={export_s:.3f} {clock}",
        flush=True,
    )
dist.destroy_process_group()

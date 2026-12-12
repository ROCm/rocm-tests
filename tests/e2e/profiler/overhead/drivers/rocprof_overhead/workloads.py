# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PyTorch workloads with distinct profiler-overhead signatures.

Each workload runs one *iteration* per ``step()`` call; the runner wraps the
call with timing, roctx markers and a device synchronize.  Every workload is
self-contained (no model downloads) and deterministic for a fixed seed.

| workload            | what dominates                      | profiler cost it exposes                  |
|---------------------|-------------------------------------|-------------------------------------------|
| launch_bound        | host dispatch of tiny kernels       | per-dispatch interception / HIP API trace |
| gemm                | large bf16 matmuls (GPU bound)      | noise floor; should be ~0                 |
| transformer_train   | realistic fwd/bwd/AdamW step        | end-user training throughput drop         |
| memcpy              | H2D/D2H copies, large and small     | memory-copy tracing / SDMA path           |
| hip_graph           | hipGraph replay of tiny kernels     | HIP graph tracing (forces legacy queues)  |
"""

from __future__ import annotations

from typing import Any

import torch


class Workload:
    name = ""
    unit = ""

    def __init__(self, device: torch.device, params: dict[str, Any]):
        self.device = device
        self.params = params

    def p(self, key: str, default: Any) -> Any:
        value = self.params.get(key, default)
        return type(default)(value) if default is not None else value

    def setup(self) -> None:
        raise NotImplementedError

    def step(self) -> float:
        """Run one iteration; return the work units it completed."""
        raise NotImplementedError

    def begin_measure(self) -> None:
        """Called once between warm-up and the measured iterations."""

    def validate(self) -> str | None:
        """Return None if results are correct, else a description of the mismatch."""
        return None

    def extra_metrics(self) -> dict[str, Any]:
        return {}


class LaunchBound(Workload):
    name = "launch_bound"
    unit = "kernels"

    def setup(self) -> None:
        self.kernels = self.p("kernels", 2000)
        self.x = torch.zeros(self.p("numel", 256), device=self.device)
        self.steps_done = 0

    def step(self) -> float:
        x = self.x
        for _ in range(self.kernels):
            x.add_(1.0)
        self.steps_done += 1
        return float(self.kernels)

    def validate(self) -> str | None:
        expected = float(self.kernels * self.steps_done)
        got = self.x[0].item()
        if got != expected:
            return f"x[0]={got} expected {expected} (dropped or duplicated dispatches)"
        return None


class Gemm(Workload):
    name = "gemm"
    unit = "TFLOP"

    def setup(self) -> None:
        n = self.p("n", 8192)
        self.reps = self.p("reps", 10)
        g = torch.Generator(device=self.device).manual_seed(0)
        self.a = torch.randn(n, n, device=self.device, dtype=torch.bfloat16, generator=g)
        self.b = torch.randn(n, n, device=self.device, dtype=torch.bfloat16, generator=g)
        self.c = torch.empty(n, n, device=self.device, dtype=torch.bfloat16)
        self.flop = 2.0 * n**3 * self.reps
        self.reference = None

    def step(self) -> float:
        for _ in range(self.reps):
            torch.matmul(self.a, self.b, out=self.c)
        return self.flop / 1e12

    def validate(self) -> str | None:
        checksum = self.c.float().sum().item()
        if self.reference is None:
            torch.matmul(self.a, self.b, out=self.c)
            self.reference = self.c.float().sum().item()
        if checksum != self.reference:
            return f"checksum {checksum} != reference {self.reference}"
        return None


class TransformerTrain(Workload):
    name = "transformer_train"
    unit = "tokens"

    def setup(self) -> None:
        torch.manual_seed(self.p("seed", 0))
        layers = self.p("layers", 8)
        d_model = self.p("d_model", 1024)
        heads = self.p("heads", 16)
        vocab = self.p("vocab", 32000)
        self.batch = self.p("batch", 8)
        self.seq = self.p("seq", 512)
        self.autocast = self.p("dtype", "bf16") == "bf16"

        layer = torch.nn.TransformerEncoderLayer(
            d_model,
            heads,
            dim_feedforward=4 * d_model,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
            device=self.device,
        )
        self.model = torch.nn.ModuleDict(
            {
                "emb": torch.nn.Embedding(vocab, d_model, device=self.device),
                "blocks": torch.nn.TransformerEncoder(layer, layers, enable_nested_tensor=False),
                "head": torch.nn.Linear(d_model, vocab, device=self.device),
            }
        )
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        g = torch.Generator(device=self.device).manual_seed(1)
        self.tokens = torch.randint(0, vocab, (self.batch, self.seq + 1), device=self.device, generator=g)
        self.mask = torch.nn.Transformer.generate_square_subsequent_mask(self.seq, device=self.device)
        self.losses = []

    def step(self) -> float:
        inp, tgt = self.tokens[:, :-1], self.tokens[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.autocast):
            h = self.model["emb"](inp)
            h = self.model["blocks"](h, mask=self.mask, is_causal=True)
            logits = self.model["head"](h)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1))
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.losses.append(loss.detach())
        return float(self.batch * self.seq)

    def validate(self) -> str | None:
        losses = torch.stack(self.losses).float().cpu()
        if not torch.isfinite(losses).all():
            return "non-finite loss"
        return None

    def extra_metrics(self) -> dict[str, Any]:
        losses = [v.item() for v in self.losses]
        return {"loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None}


class Memcpy(Workload):
    name = "memcpy"
    unit = "GB"

    def setup(self) -> None:
        big = self.p("big_mb", 256) * 1024 * 1024 // 4
        small = self.p("small_kb", 4) * 1024 // 4
        self.small_count = self.p("small_count", 200)
        self.h_big = torch.arange(big, dtype=torch.float32).pin_memory()
        self.d_big = torch.empty(big, dtype=torch.float32, device=self.device)
        self.h_back = torch.empty(big, dtype=torch.float32).pin_memory()
        self.h_small = torch.ones(small, dtype=torch.float32).pin_memory()
        self.d_small = torch.empty(small, dtype=torch.float32, device=self.device)
        self.bytes = (2 * big + self.small_count * small) * 4

    def step(self) -> float:
        self.d_big.copy_(self.h_big, non_blocking=True)
        for _ in range(self.small_count):
            self.d_small.copy_(self.h_small, non_blocking=True)
        self.h_back.copy_(self.d_big, non_blocking=True)
        return self.bytes / 1e9

    def validate(self) -> str | None:
        if not torch.equal(self.h_back, self.h_big):
            return "D2H readback differs from H2D source"
        return None


class HipGraph(Workload):
    name = "hip_graph"
    unit = "kernels"

    def setup(self) -> None:
        self.kernels = self.p("kernels", 500)
        self.replays = self.p("replays", 10)
        self.x = torch.zeros(self.p("numel", 256), device=self.device)
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), torch.cuda.graph(self.graph, stream=stream):
            for _ in range(self.kernels):
                self.x.add_(1.0)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.x.zero_()
        self.replayed = 0

    def step(self) -> float:
        for _ in range(self.replays):
            self.graph.replay()
        self.replayed += self.replays
        return float(self.kernels * self.replays)

    def validate(self) -> str | None:
        expected = float(self.kernels * self.replayed)
        got = self.x[0].item()
        if got != expected:
            return f"x[0]={got} expected {expected} (graph replay lost work)"
        return None


WORKLOADS: dict[str, type[Workload]] = {
    cls.name: cls for cls in (LaunchBound, Gemm, TransformerTrain, Memcpy, HipGraph)
}

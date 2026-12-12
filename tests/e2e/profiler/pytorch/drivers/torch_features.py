# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PyTorch profiling features with known counts, one case per process.

  torch_features.py <case> <outdir>

Every case runs TORCH_FEATURES_WARMUP (3) warm-up iterations, then TORCH_FEATURES_N (20) measured iterations inside
the NVTX range
"rpo:window" (torch.cuda.nvtx reaches ROCTx), with a synchronize at both ends, so a rocprofv3 trace can be cut to the
same window that torch.profiler and Proton see.

  eager            GEMM + elementwise + a 4 MiB pinned H2D and D2H copy per iteration
  markers          record_function("rpo:rf") and torch.cuda.nvtx range "rpo:nvtx" around one kernel per iteration
  compile_default  torch.compile (Inductor Triton kernel + GEMM)
  compile_autotune torch.compile(mode="max-autotune-no-cudagraphs"): candidates are benchmarked during warm-up only
                   (GEMM backends from TORCH_FEATURES_GEMM_BACKENDS, default TRITON,ATEN; the features driver sets
                   TRITON)
  compile_graphs   torch.compile(mode="reduce-overhead"): replays through HIP graphs
  triton_jit       a hand-written @triton.jit kernel; launches counted by Triton's launch hook
  (TORCH_FEATURES_TRITON_ITERS and
                   TORCH_FEATURES_TRITON_ELEMS make it longer)
  memsnap          _record_memory_history + _snapshot: 8 allocations of known size must be in the snapshot
  exec_trace       ExecutionTraceObserver with torch.profiler on a compiled function: valid file, Triton kernel files
                   (TORCH_FEATURES_COMPILE_MODE selects the torch.compile mode, TORCH_FEATURES_GEMM_BACKENDS the
                   max-autotune GEMM
                   backends, default TRITON,ATEN; TRITON alone makes Inductor use its Triton GEMM template triton_tem_*)
  limit            5,000 tiny kernels in the window (for the Kineto event limit)
  collective       all_reduce under torchrun (RANK/WORLD_SIZE from the launcher); rank 0 writes the results
  device           fill + add_ on cuda:TORCH_FEATURES_DEVICE (default 0) after torch.cuda.set_device, for the device
  labels of
                   kernel records, memory events and deviceProperties (run with TORCH_FEATURES_PROFILE_MEMORY=1)

In-process tools, from the environment:
  TORCH_FEATURES_TPROF=1           torch.profiler over the window (record_shapes), trace in <outdir>/tprof.json
  TORCH_FEATURES_PROFILE_MEMORY=1  the same profiler with profile_memory=True (memory events carry the torch device
  index)
  TORCH_FEATURES_PROTON=late       Proton (default backend) imported and started after warm-up, <outdir>/proton.hatchet
  TORCH_FEATURES_PROTON=early      the same, but triton.profiler is imported before torch
  TORCH_FEATURES_PROTON=import     triton.profiler imported after warm-up, no Proton session (the import alone
  switches the
                           SDK off the inline dispatch path, a known defect)

Prints "CASE <case> n=<N> warmup=<W> ok=<1|0> key=value ..." (rank 0 only for collective).
"""

import json
import os
import sys

if os.environ.get("TORCH_FEATURES_PROTON") == "early":
    import triton.profiler as _proton_early  # noqa: F401  (must be loaded before torch initializes HIP)

import torch

CASE, OUT = sys.argv[1], sys.argv[2]
N = int(os.environ.get("TORCH_FEATURES_N", "20"))
W = int(os.environ.get("TORCH_FEATURES_WARMUP", "3"))
TPROF = os.environ.get("TORCH_FEATURES_TPROF") == "1"
PROTON = os.environ.get("TORCH_FEATURES_PROTON", "")
RANK = int(os.environ.get("RANK", "0"))
os.makedirs(OUT, exist_ok=True)
res = {"n": N, "warmup": W}


def window(body, iters=N):
    """Runs body() iters times inside rpo:window under the requested in-process tools."""
    torch.cuda.synchronize()
    proton = None
    if PROTON == "import":
        import triton.profiler  # noqa: F401
    elif PROTON:
        import triton.profiler as proton

        proton.start(os.path.join(OUT, "proton"), hook="triton")
    prof = None
    if TPROF and RANK == 0:
        prof = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
            profile_memory=os.environ.get("TORCH_FEATURES_PROFILE_MEMORY") == "1",
        )
        prof.__enter__()
    torch.cuda.nvtx.range_push("rpo:window")
    for _ in range(iters):
        body()
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    if prof is not None:
        prof.__exit__(None, None, None)
        prof.export_chrome_trace(os.path.join(OUT, "tprof.json"))
    if proton is not None:
        proton.finalize()


def warm(body):
    for _ in range(W):
        body()
    torch.cuda.synchronize()


def f_fused(a, b):
    return torch.nn.functional.gelu(a @ b).sum(dim=-1) * 2.0 + a.cos().sum(dim=-1)


def case_eager():
    a = torch.randn(1024, 1024, device="cuda")
    b = torch.randn(1024, 1024, device="cuda")
    h_src = torch.ones(1 << 20).pin_memory()
    h_dst = torch.empty(1 << 20).pin_memory()
    d = torch.empty(1 << 20, device="cuda")

    def body():
        c = a @ b
        c.add_(a)
        d.copy_(h_src, non_blocking=True)
        h_dst.copy_(d, non_blocking=True)

    warm(body)
    window(body)
    res.update(copies_per_iter=2, copy_bytes=4 << 20, ok=int(bool(h_dst[0] == 1)))


def case_markers():
    a = torch.randn(1 << 20, device="cuda")

    def body():
        with torch.profiler.record_function("rpo:rf"):
            torch.cuda.nvtx.range_push("rpo:nvtx")
            a.sin_()
            torch.cuda.nvtx.range_pop()

    warm(body)
    window(body)
    res.update(rf=N, nvtx=N, ok=1)


def case_compile(mode):
    if mode and mode.startswith("max-autotune"):
        import torch._inductor.config as ic

        ic.max_autotune_gemm_backends = os.environ.get("TORCH_FEATURES_GEMM_BACKENDS") or "TRITON,ATEN"
    a = torch.randn(512, 512, device="cuda")
    b = torch.randn(512, 512, device="cuda")
    cf = torch.compile(f_fused, mode=mode) if mode else torch.compile(f_fused)
    ref = f_fused(a, b)
    out = {}

    def body():
        out["y"] = cf(a, b)

    warm(body)
    window(body)
    ok = torch.allclose(out["y"], ref, rtol=1e-2, atol=1e-1)
    res.update(ok=int(bool(ok)))


def case_triton_jit():
    import triton
    import triton.language as tl

    @triton.jit
    def add_kernel(x, y, z, n, BLOCK: tl.constexpr, ITERS: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        v = tl.load(x + i, mask=m) + tl.load(y + i, mask=m)
        for _ in range(ITERS):  # 2.0 is a fixed point of v * 0.5 + 1.0, so the result stays exact
            v = v * 0.5 + 1.0
        tl.store(z + i, v, mask=m)

    iters = int(os.environ.get("TORCH_FEATURES_TRITON_ITERS", "0"))  # > 0: a longer kernel, e.g. for PC sampling
    x = torch.ones(int(os.environ.get("TORCH_FEATURES_TRITON_ELEMS", str(1 << 20))), device="cuda")
    y = torch.ones_like(x)
    z = torch.empty_like(x)
    hook = {"n": 0, "active": False}

    def on_launch(meta):
        if hook["active"]:
            hook["n"] += 1

    chain = getattr(getattr(triton, "knobs", None), "runtime", None)
    chain = getattr(chain, "launch_enter_hook", None)
    res["hook"] = int(hasattr(chain, "add"))  # a hook chain shared with Proton: add to it, never replace it
    if res["hook"]:
        chain.add(on_launch)

    def body():
        add_kernel[(x.numel() // 1024,)](x, y, z, x.numel(), BLOCK=1024, ITERS=iters)

    warm(body)
    hook["active"] = True
    window(body)
    hook["active"] = False
    if res["hook"]:
        chain.remove(on_launch)
    res.update(hook_launches=hook["n"], ok=int(bool((z == 2).all())))


def case_memsnap():
    sizes = [(i + 1) * (2 << 20) for i in range(8)]  # multiples of 2 MiB: the allocator does not round them
    raised = ""
    try:
        torch.cuda.memory._record_memory_history(max_entries=100000)
    except Exception as e:  # e.g. not supported with the hipMallocAsync backend
        raised = type(e).__name__
    keep = []

    def body():
        pass

    window(body, iters=1)
    for s in sizes:
        keep.append(torch.empty(s // 4, dtype=torch.float32, device="cuda"))
    torch.cuda.synchronize()
    found = 0
    if not raised:
        snap = torch.cuda.memory._snapshot()
        allocs = [e["size"] for tr in snap.get("device_traces", []) for e in tr if e.get("action") == "alloc"]
        found = sum(1 for s in sizes if s in allocs)
        torch.cuda.memory._record_memory_history(enabled=None)
    async_alloc = "hipMallocAsync" in os.environ.get("PYTORCH_HIP_ALLOC_CONF", "") + os.environ.get(
        "PYTORCH_CUDA_ALLOC_CONF", ""
    )
    res.update(
        allocs_expected=len(sizes),
        allocs_found=found,
        raised=raised or "-",
        ok=int((bool(raised) and async_alloc) or (not raised and found == len(sizes))),
    )


def case_exec_trace():
    from torch.profiler import ExecutionTraceObserver

    mode = os.environ.get("TORCH_FEATURES_COMPILE_MODE") or None
    if mode and mode.startswith("max-autotune"):
        import torch._inductor.config as ic

        ic.max_autotune_gemm_backends = os.environ.get("TORCH_FEATURES_GEMM_BACKENDS") or "TRITON,ATEN"
    a = torch.randn(512, 512, device="cuda")
    b = torch.randn(512, 512, device="cuda")
    cf = torch.compile(f_fused, mode=mode)
    warm(lambda: cf(a, b))
    path = os.path.join(OUT, "et.json")
    et = ExecutionTraceObserver().register_callback(path)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
        execution_trace_observer=et,
    ) as p:  # kwinputs only with shapes
        torch.cuda.nvtx.range_push("rpo:window")
        for _ in range(N):
            cf(a, b)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
    p.export_chrome_trace(os.path.join(OUT, "tprof.json"))
    nodes, triton_nodes, named, tem_nodes, tem_named = 0, 0, 0, 0, 0
    try:
        with open(path) as fh:
            data = json.load(fh)
        nodes = len(data.get("nodes", []))
        for nd in data.get("nodes", []):
            attrs = {x.get("name"): x.get("value") for x in nd.get("attrs", [])}
            name = str(nd.get("name", ""))
            if name.startswith("triton_"):
                has = int(attrs.get("kernel_backend") == "triton" and bool(attrs.get("kernel_file")))
                triton_nodes += 1
                named += has
                if name.startswith("triton_tem_"):
                    tem_nodes += 1
                    tem_named += has
    except (OSError, ValueError):
        pass
    res.update(
        et_nodes=nodes,
        et_triton_nodes=triton_nodes,
        et_triton_with_kernel_file=named,
        et_template_nodes=tem_nodes,
        et_template_with_kernel_file=tem_named,
        gemm_backends=os.environ.get("TORCH_FEATURES_GEMM_BACKENDS") or "-",
        ok=int(nodes > 0 and triton_nodes > 0),
    )


def case_limit():
    x = torch.zeros(1, device="cuda")
    warm(lambda: x.add_(1))
    window(lambda: x.add_(1), iters=5000)
    res.update(launches=5000, ok=int(bool(x.item() == W + 5000)))


def case_collective():
    import torch.distributed as dist

    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group("nccl")
    ws = dist.get_world_size()
    t = torch.ones(1 << 20, device="cuda")

    def body():
        t.fill_(1.0)
        dist.all_reduce(t)

    warm(body)
    window(body)
    ok = bool((t == ws).all())
    dist.destroy_process_group()
    res.update(world_size=ws, ok=int(ok))


def case_device():
    n = int(os.environ.get("TORCH_FEATURES_DEVICE", "0"))
    if n >= torch.cuda.device_count():
        res.update(torch_device=n, device_count=torch.cuda.device_count(), ok=0)
        return
    torch.cuda.set_device(n)
    dev = torch.device("cuda", n)
    x = torch.zeros(1024, device=dev)

    def body():
        x.add_(torch.ones(1024, device=dev))  # a fill and an add kernel, one allocation and free per iteration

    warm(body)
    window(body)
    bus = getattr(torch.cuda.get_device_properties(dev), "pci_bus_id", "-")
    res.update(
        torch_device=n,
        device_count=torch.cuda.device_count(),
        pci_bus_id=bus,
        visible="ROCR:" + (os.environ.get("ROCR_VISIBLE_DEVICES") or "-"),
        ok=int(bool((x == W + N).all())),
    )


CASES = {
    "eager": case_eager,
    "markers": case_markers,
    "compile_default": lambda: case_compile(None),
    "compile_autotune": lambda: case_compile("max-autotune-no-cudagraphs"),
    "compile_graphs": lambda: case_compile("reduce-overhead"),
    "triton_jit": case_triton_jit,
    "memsnap": case_memsnap,
    "exec_trace": case_exec_trace,
    "limit": case_limit,
    "collective": case_collective,
    "device": case_device,
}

if __name__ == "__main__":
    if CASE == "list":
        print(" ".join(CASES))
        sys.exit(0)
    CASES[CASE]()
    if RANK == 0:
        print(f"CASE {CASE} " + " ".join(f"{k}={v}" for k, v in res.items()), flush=True)
    sys.exit(0 if res.get("ok") else 1)

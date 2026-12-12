# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Startup and first-use cost of common PyTorch GPU ops (code-object loading happens at first use).

  python torch_first_ops.py
Prints "FIRST op=<name> ms=<x>" for the first and "STEADY op=<name> ms=<x>" for a repeat call.
Compare default vs ROCPROFILER_REGISTER_ENABLED=0 to isolate always-on rocprofiler-sdk work.
"""

import time

t_import = time.perf_counter()
import torch  # noqa: E402

print(f"FIRST op=import_torch ms={1000 * (time.perf_counter() - t_import):.1f}", flush=True)


def timed(name, fn):
    for tag in ("FIRST", "STEADY"):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        print(f"{tag} op={name} ms={1000 * (time.perf_counter() - t):.1f}", flush=True)


timed("cuda_init_ones", lambda: torch.ones(4, device="cuda"))
a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
timed("matmul_fp16", lambda: a @ a)
x = torch.randn(32, 64, 56, 56, device="cuda", dtype=torch.float16)
conv = torch.nn.Conv2d(64, 64, 3, padding=1).cuda().half()
timed("conv2d_fp16", lambda: conv(x))
q = torch.randn(8, 16, 1024, 64, device="cuda", dtype=torch.float16)
timed("sdpa_fp16", lambda: torch.nn.functional.scaled_dot_product_attention(q, q, q))
timed("softmax_layernorm", lambda: torch.nn.functional.layer_norm(torch.softmax(a, -1), (4096,)))

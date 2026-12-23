# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""P-12: does PyTorch's CU carve-out survive profiling?

  python3 torch_carveout.py
Times bf16 matmuls (and a linear layer with bias) with carve-out 0 and with most CUs carved out
(torch._C._set_sm_carveout_experimental). Prints CARVE lines; ratio > 1 means the carve-out took effect.
"""

import time

import torch

dev = "cuda"
cus = torch.cuda.get_device_properties(0).multi_processor_count
a = torch.randn(8192, 8192, dtype=torch.bfloat16, device=dev)
b = torch.randn(8192, 8192, dtype=torch.bfloat16, device=dev)
lin = torch.nn.Linear(8192, 8192, dtype=torch.bfloat16, device=dev)


def bench(fn, n=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1e3


res = {}
c = cus - 32 if cus > 64 else cus // 2  # most CUs carved out; small GPUs (16-60 CUs) keep half
for carve in (0, c):
    torch._C._set_sm_carveout_experimental(carve if carve else None)
    res[carve] = (bench(lambda: a @ b), bench(lambda: lin(a)))
    print(f"CARVE cus={cus} carved={carve} matmul_ms={res[carve][0]:.3f} linear_ms={res[carve][1]:.3f}", flush=True)
torch._C._set_sm_carveout_experimental(None)
print(
    f"CARVE ratio matmul={res[c][0] / res[0][0]:.2f} linear={res[c][1] / res[0][1]:.2f} "
    "(1.00 = carve-out had no effect)",
    flush=True,
)

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PyTorch workload for step attribution: <steps> identical training-like steps, each inside an NVTX range step_<i>
(torch.cuda.nvtx, which reaches ROCTx on ROCm), with a synchronize at the end of every step so no kernel of one step
runs inside the next range. Step 0 and 1 are warm-up (library loading, autotuning); later steps launch the same kernels.

  torch_steps.py [steps] [size]

Prints "EXPECT steps=<n> warmup=2" and "DONE ok=<1|0> loss=<value>".
"""

import sys

import torch


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    torch.manual_seed(0)
    dev = torch.device("cuda")
    w1 = torch.randn(n, n, device=dev, requires_grad=True)
    w2 = torch.randn(n, n, device=dev, requires_grad=True)
    x = torch.randn(256, n, device=dev)
    opt = torch.optim.SGD([w1, w2], lr=1e-4)
    loss = None
    for i in range(steps):
        torch.cuda.nvtx.range_push(f"step_{i}")
        opt.zero_grad(set_to_none=True)
        h = torch.relu(x @ w1)
        loss = (h @ w2).square().mean()
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
    ok = loss is not None and bool(torch.isfinite(loss))
    print(f"EXPECT steps={steps} warmup=2", flush=True)
    print(f"DONE ok={int(ok)} loss={float(loss):.6g}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

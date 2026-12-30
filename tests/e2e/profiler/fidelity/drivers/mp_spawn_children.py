# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A PyTorch parent that uses the GPU and starts 4 spawn children that each run 50 GPU multiplications.

Prints one line: MP10 <sorted child results> <child exit codes>.
"""

import multiprocessing as mp

import torch


def work(q):
    x = torch.ones(1 << 20, device="cuda")
    for _ in range(50):
        x = x * 1.0001
    q.put(round(float(x.sum()), 3))


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    ps = [ctx.Process(target=work, args=(q,)) for _ in range(4)]
    torch.ones(1, device="cuda")
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    print("MP10", sorted(q.get() for _ in ps), [p.exitcode for p in ps])

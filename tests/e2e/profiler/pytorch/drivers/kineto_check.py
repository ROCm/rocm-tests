# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Kineto (torch.profiler) checks on ROCm.

    python3 kineto_check.py idle    [iters]   # torch imported, profiler never started
    python3 kineto_check.py profile [iters]   # torch.profiler(CPU+CUDA) around the measured loop

Prints one line ``KCHECK {json}`` with the expected kernel count, the GPU kernel events Kineto
recorded (profile mode) and the loop time. The measured loop is wrapped in the roctx range
``rpo:measure`` so a surrounding rocprofv3 trace can be windowed to the same kernels.
"""

import json
import sys
import time

import roctx
from roctx import MEASURE_RANGE
import torch

KERNELS_PER_ITER = 500


def main():
    mode = sys.argv[1]
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    x = torch.zeros(256, device="cuda")

    def work():
        for _ in range(KERNELS_PER_ITER):
            x.add_(1.0)
        torch.cuda.synchronize()

    work()
    x.zero_()
    torch.cuda.synchronize()
    res = {"mode": mode, "iters": iters, "expected_kernels": KERNELS_PER_ITER * iters}
    t0 = time.perf_counter()
    if mode == "profile":
        from torch.profiler import ProfilerActivity, profile

        with (
            profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof,
            roctx.range_(MEASURE_RANGE),
        ):
            for _ in range(iters):
                work()
        res["loop_s"] = time.perf_counter() - t0
        gpu = [e for e in prof.events() if e.device_type.name == "CUDA"]
        res["kineto_gpu_events"] = len(gpu)
        res["kineto_gpu_kernel_names"] = sorted({e.name for e in gpu})[:5]
    else:
        with roctx.range_(MEASURE_RANGE):
            for _ in range(iters):
                work()
        res["loop_s"] = time.perf_counter() - t0
    res["correct"] = x[0].item() == float(KERNELS_PER_ITER * iters)
    print("KCHECK " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()

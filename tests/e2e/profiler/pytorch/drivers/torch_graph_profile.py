# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.profiler (Kineto) completeness on CUDA-graph replay vs eager.

  python3 torch_graph_profile.py [nodes ...]
For each graph size, captures `nodes` small in-place ops into a torch.cuda.CUDAGraph, replays it
`replays` times inside torch.profiler, and counts GPU kernel events in the profile. Same ops run
eagerly as a control. Prints "TORCH_GRAPH mode=<graph|eager> nodes=<n> replays=<r> expected=<e> got=<g> delay_ms=<d>".
GRAPH_STOP_DELAY_S=<s> waits that long after the final synchronize before the profiler stops (control for the
stop/flush race: Kineto in torch 2.15 flushes once, records of the last replay that arrive later are dropped).
"""

import os
import sys
import time

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile


def kernels_in(prof):
    return sum(1 for e in prof.events() if e.device_type == DeviceType.CUDA)


DELAY_S = float(os.environ.get("GRAPH_STOP_DELAY_S", "0"))


def main():
    sizes = [int(x) for x in sys.argv[1:]] or [4, 16, 64, 256, 1024]
    x = torch.zeros(1024, device="cuda")
    for n in sizes:
        replays = max(8, 4096 // n)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                for _ in range(n):
                    x.add_(1)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(n):
                x.add_(1)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            for _ in range(replays):
                g.replay()
            torch.cuda.synchronize()
            time.sleep(DELAY_S)
        print(
            f"TORCH_GRAPH mode=graph nodes={n} replays={replays} expected={n * replays} got={kernels_in(p)} "
            f"delay_ms={DELAY_S * 1e3:.0f}",
            flush=True,
        )
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            for _ in range(replays):
                for _ in range(n):
                    x.add_(1)
            torch.cuda.synchronize()
            time.sleep(DELAY_S)
        print(
            f"TORCH_GRAPH mode=eager nodes={n} replays={replays} expected={n * replays} got={kernels_in(p)} "
            f"delay_ms={DELAY_S * 1e3:.0f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

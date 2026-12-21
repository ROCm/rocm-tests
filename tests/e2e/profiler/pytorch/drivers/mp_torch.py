# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PyTorch multiprocessing children under rocprofv3 or torch.profiler.

  python3 mp_torch.py <spawn|fork|forkserver> <parent_init 0|1> [child_profiler 0|1]
The parent optionally touches CUDA first. Two children each run 100 `torch.cuda._sleep` kernels.
With child_profiler=1 each child wraps its work in torch.profiler and reports the GPU events it saw.
Prints "TORCH_CHILD pid=<pid> method=<m> ok=<bool> [kineto_gpu_events=<n>]".
"""

import multiprocessing as mp
import os
import sys

import torch


def child(prof):
    events = None
    if prof:
        from torch.autograd import DeviceType
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            for _ in range(100):
                torch.cuda._sleep(1000)
            torch.cuda.synchronize()
        events = sum(1 for e in p.events() if e.device_type == DeviceType.CUDA)
    else:
        for _ in range(100):
            torch.cuda._sleep(1000)
        torch.cuda.synchronize()
    extra = f" kineto_gpu_events={events}" if events is not None else ""
    print(f"TORCH_CHILD pid={os.getpid()} method={mp.get_start_method()} ok=True{extra}", flush=True)


def main():
    method, parent_init = sys.argv[1], int(sys.argv[2])
    prof = len(sys.argv) > 3 and sys.argv[3] == "1"
    mp.set_start_method(method)
    print(f"TORCH_PARENT pid={os.getpid()} method={method} parent_init={parent_init}", flush=True)
    if parent_init:
        torch.ones(1, device="cuda")
        torch.cuda.synchronize()
    procs = [mp.Process(target=child, args=(prof,)) for _ in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
        print(f"TORCH_PARENT child pid={p.pid} exitcode={p.exitcode}", flush=True)


if __name__ == "__main__":
    main()

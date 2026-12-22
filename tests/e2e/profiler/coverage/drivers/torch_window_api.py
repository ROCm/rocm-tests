# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Does torch.cuda.profiler.start()/stop() (or ROCTx resume/pause) window a rocprofv3 trace on ROCm?

Usage: python torch_window_api.py {torch|roctx|none}
Runs 30 steps of 4 matmuls; the window covers steps 10..19 (40 matmuls). The roctx mode loads the ROCTx library of the
ROCm build under test only ($ROCM_PATH/lib); without it the script prints ROCTX_LIBRARY_MISSING and exits 3.
"""

import ctypes
import glob
import os
import sys

import torch

mode = sys.argv[1] if len(sys.argv) > 1 else "none"
roctx = None
if mode == "roctx":
    root = os.environ.get("ROCM_PATH", "")
    libs = sorted(glob.glob(f"{root}/lib/librocprofiler-sdk-roctx.so*")) if root else []
    if not libs:
        print(f"ROCTX_LIBRARY_MISSING: no librocprofiler-sdk-roctx.so* in {root or '$ROCM_PATH (not set)'}/lib")
        sys.exit(3)
    lib = libs[0]
    print(f"roctx library: {lib}")
    roctx = ctypes.CDLL(lib)
    roctx.roctxProfilerResume.argtypes = [ctypes.c_uint64]
    roctx.roctxProfilerPause.argtypes = [ctypes.c_uint64]

a = torch.randn(1024, 1024, device="cuda")
b = torch.randn(1024, 1024, device="cuda")
torch.cuda.synchronize()
for step in range(30):
    if step == 10:
        if mode == "torch":
            torch.cuda.profiler.start()
        elif mode == "roctx":
            roctx.roctxProfilerResume(0)
    for _ in range(4):
        a = torch.mm(a, b) * 1e-3
    torch.cuda.synchronize()
    if step == 19:
        if mode == "torch":
            torch.cuda.profiler.stop()
        elif mode == "roctx":
            roctx.roctxProfilerPause(0)
print(f"mode={mode} done")

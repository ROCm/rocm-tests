# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Peak-throughput limiter (PTL) state around counter collection (node side). Spec: bin (pmc_fixed), gpu.

The driver exposes the state in sysfs (<device>/ptl/ptl_enable, ptl_format) only when the GPU firmware supports PTL.
The state is read before, 3 s into and after `pmc_fixed a 20000 20000` under rocprofv3 --pmc SQ_WAVES, then (with
rocprof-sys-run and root or passwordless sudo) before, 5 s into and after a root rocprof-sys device-counter session
around the same program. Result: the states, exit codes; no_ptl when the sysfs files are absent; idle_wait_left when
another process keeps memory or queues on the GPU.
"""

from __future__ import annotations

import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

SYSENV = {
    "ROCPROFSYS_TRACE": "0",
    "ROCPROFSYS_PROFILE": "0",
    "ROCPROFSYS_USE_SAMPLING": "0",
    "ROCPROFSYS_GPU_PERF_COUNTERS": "SQ_WAVES",
}


def state(d: str) -> str:
    def rd(f):
        try:
            with open(f"{d}/{f}") as fh:
                return fh.read()
        except OSError as e:
            return str(e)

    return f"enable={''.join(rd('ptl_enable').split())}/format={','.join(rd('ptl_format').split())}"


def main() -> None:
    s = n.spec()
    w, g = s["work"], s["gpu"]
    out = {"idle_wait_left": n.wait_idle_gpu(g, 30)}
    if out["idle_wait_left"]:
        n.emit(out)
        return
    d = f"/sys/bus/pci/devices/{n.gpu_bdf(g)}/ptl"
    out["path"] = d
    if not os.access(f"{d}/ptl_enable", os.R_OK):
        out["no_ptl"] = True
        out["amdgpu_ptl"] = n.read("/sys/module/amdgpu/parameters/ptl").strip()
        n.emit(out)
        return
    out["before"] = state(d)
    p = n.start(
        [
            s["rocprofv3"],
            "--pmc",
            "SQ_WAVES",
            "-f",
            "csv",
            "-d",
            f"{w}/pmc",
            "-o",
            "run",
            "--",
            s["bin"],
            "a",
            "20000",
            "20000",
        ],
        f"{w}/pmc.log",
    )
    time.sleep(3)
    out["pmc_during"] = state(d)
    out["pmc_rc"] = n.wait(p, 900)
    out["pmc_after"] = state(d)
    if out["pmc_rc"] != 0:
        out["pmc_tail"] = n.read(f"{w}/pmc.log")[-2000:]
    n.drop(f"{w}/pmc")
    if shutil.which("rocprof-sys-run") and n.sudo_ok():
        out["devcnt_before"] = state(d)
        cmd, env = n.as_root(
            ["rocprof-sys-run", "--", s["bin"], "a", "20000", "20000"], {**SYSENV, "ROCPROFSYS_OUTPUT_PATH": f"{w}/sys"}
        )
        p = n.start(cmd, f"{w}/sys.log", env=env)
        time.sleep(5)
        out["devcnt_during"] = state(d)
        out["devcnt_rc"] = n.wait(p, 900)
        out["devcnt_after"] = state(d)
        if out["devcnt_rc"] != 0:
            out["devcnt_tail"] = n.read(f"{w}/sys.log")[-2000:]
        n.chown_back(f"{w}/sys")
    n.log(str({k: v for k, v in out.items() if not k.endswith("_tail")}))
    n.emit(out)


if __name__ == "__main__":
    main()

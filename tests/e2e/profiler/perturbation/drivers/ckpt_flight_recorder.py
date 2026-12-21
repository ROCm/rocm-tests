# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""DDP with asynchronous checkpoints, then a forced collective hang with the flight recorder (node side). Spec: python,
workloads, ranks, free_gb (40).

workloads/ckpt_hang.py under torchrun (60 steps, async save every 20), 900 s per job (the whole process group is killed
then). Checkpoint phase: unprofiled, every rank under rocprofv3 --kernel-trace (per-pid CSV), and a torch.profiler
window over steps 18-22 (WORKLOAD_TPROF_WINDOW). Hang phase (rank 1 stops calling collectives at step 30; the 60 s
process-group timeout fires the watchdog, which dumps the flight recorder): unprofiled and under kernel trace. Each
checkpoint job writes two saves of the model and optimizer state (about 15 GB each) to the work directory: with less
than free_gb free there the driver runs nothing and reports the free space. Result per job: exit code (console tail of a
failed checkpoint job), seconds, saves on disk, flight-recorder dump files, ranks with kernel records, HANG_START lines,
rank 0's CKPT line; the torch.profiler traces' TRACES line (TRACES_ERROR when counting failed).
"""

from __future__ import annotations

import os
import random
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n


def job(s: dict, tag: str, profiled: bool, hang: int, extra: dict | None = None) -> dict:
    w = s["work"]
    ck, kt, fr = f"{w}/ck_{tag}", f"{w}/kt_{tag}", f"{w}/fr_{tag}"
    n.drop(ck, kt, fr)
    os.makedirs(ck)
    os.makedirs(fr)
    pre = [s["rocprofv3"], "--kernel-trace", "--output-format", "csv", "-d", f"{kt}/%pid%", "-o", "run", "--"]
    env = {
        "TORCH_NCCL_TRACE_BUFFER_SIZE": "2000",
        "TORCH_NCCL_DUMP_ON_TIMEOUT": "1",
        "TORCH_NCCL_DEBUG_INFO_TEMP_FILE": f"{fr}/rank_",
        "TORCH_FR_DUMP_TEMP_FILE": f"{fr}/rank_",
        **(extra or {}),
    }
    port = str(29600 + random.randrange(300))  # nosec B311 - a free port, not security
    cmd = [
        s["python"],
        "-m",
        "torch.distributed.run",
        "--nproc_per_node",
        str(s["ranks"]),
        "--master_port",
        port,
        "--no-python",
        *(pre if profiled else []),
        s["python"],
        f"{s['workloads']}/ckpt_hang.py",
        ck,
        "60",
        "20",
        str(hang),
    ]
    t0 = time.monotonic()
    rc = n.run(cmd, f"{w}/{tag}.log", 900, env=env)
    res = {
        "rc": rc,
        "wall_s": round(time.monotonic() - t0),
        "saves_on_disk": len([x for x in os.listdir(ck) if x.startswith("step")]),
        "fr_dumps": len(os.listdir(fr)),
        "ranks_with_kernels": n.ranks_with_kernels(kt) if profiled else 0,
        "hang_started": n.read(f"{w}/{tag}.log").count("HANG_START"),
        "line": n.first_line(f"{w}/{tag}.log", r"^CKPT"),
    }
    n.log(f"{tag}: {res}")
    if rc != 0 and hang < 0:
        res["tail"] = n.read(f"{w}/{tag}.log")[-2000:]
    n.drop(kt, ck)
    return res


def count_traces(s: dict, tp: str) -> str:
    """The TRACES line of count_torch_traces.py, or 'TRACES_ERROR <why>' when it failed or ran over 600 s."""
    try:
        r = subprocess.run(
            [s["python"], f"{s['workloads']}/count_torch_traces.py", tp], capture_output=True, text=True, timeout=600
        )
    except subprocess.TimeoutExpired:
        return "TRACES_ERROR count_torch_traces.py ran over 600 s"
    except OSError as e:
        return f"TRACES_ERROR {e}"
    line = next((x for x in r.stdout.splitlines() if x.startswith("TRACES")), "")
    return line or f"TRACES_ERROR count_torch_traces.py rc {r.returncode}: {r.stderr[-300:]}"


def main() -> None:
    s = n.spec()
    w = s["work"]
    free_gb = shutil.disk_usage(w).free / 2**30
    if free_gb < float(s.get("free_gb", 40)):
        n.emit({"disk_free_gb": round(free_gb, 1), "disk_needed_gb": float(s.get("free_gb", 40))})
        return
    out = {"ck_none": job(s, "ck_none", False, -1), "ck_kernel": job(s, "ck_kernel", True, -1)}
    tp = f"{w}/tp"
    n.drop(tp)
    os.makedirs(tp)
    out["ck_tprof"] = job(s, "ck_tprof", False, -1, {"WORKLOAD_TPROF_WINDOW": "18:23", "WORKLOAD_TPROF_DIR": tp})
    out["traces"] = count_traces(s, tp)
    out["hang_none"] = job(s, "hang_none", False, 30)
    out["hang_kernel"] = job(s, "hang_kernel", True, 30)
    n.emit(out)


if __name__ == "__main__":
    main()

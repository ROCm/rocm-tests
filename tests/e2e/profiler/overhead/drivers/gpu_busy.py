#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Wait until no other process holds device memory or a queue on the given GPUs (KFD sysfs); print what is left.

  gpu_busy.py <max_s> <ROCr index>[,<index>...] [--exclude pid,pid]

ROCr numbers GPUs in KFD topology node order (readable nodes with SIMDs). A process is on a GPU when its
/sys/class/kfd/kfd/proc/<pid>/vram_<gpu_id> is above 0 or one of its queues has that gpu_id. Prints one JSON line:
{"pids": [...], "gpu_ids": [...], "waited_s": s}; an empty list means the GPUs were free (within max_s).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

TOPO = Path("/sys/class/kfd/kfd/topology/nodes")
PROC = Path("/sys/class/kfd/kfd/proc")


def _int(p: Path) -> int:
    try:
        return int(p.read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return 0


def gpu_ids() -> list[int]:
    """gpu_id of every KFD GPU node this process can read, in node order. A GPU outside a container's device cgroup
    reads as EPERM and ROCr skips it, so it is skipped here too."""
    out = []
    for node in sorted((p for p in TOPO.glob("*") if p.name.isdigit()), key=lambda p: int(p.name)):
        try:
            props = (node / "properties").read_text() if (node / "properties").exists() else ""
        except OSError:
            continue
        simd = next((int(x.split()[1]) for x in props.splitlines() if x.startswith("simd_count ")), 0)
        if simd > 0:
            out.append(_int(node / "gpu_id"))
    return out


def on_gpus(ids: set[int], exclude: set[int]) -> list[int]:
    pids = []
    for d in PROC.glob("*"):
        if not d.name.isdigit() or int(d.name) in exclude:
            continue
        queues = {_int(q) for q in d.glob("queues/*/gpuid")}
        if queues & ids or any(_int(d / f"vram_{g}") > 0 for g in ids):
            pids.append(int(d.name))
    return sorted(pids)


def main(argv: list[str]) -> int:
    max_s, idx = float(argv[1]), [int(x) for x in argv[2].split(",") if x]
    exclude = {int(x) for x in argv[argv.index("--exclude") + 1].split(",") if x} if "--exclude" in argv else set()
    all_ids = gpu_ids()
    ids = {all_ids[i] for i in idx if i < len(all_ids)}
    t0 = time.monotonic()
    while True:
        pids = on_gpus(ids, exclude)
        if not pids or time.monotonic() - t0 >= max_s:
            break
        time.sleep(1)
    print(json.dumps({"pids": pids, "gpu_ids": sorted(ids), "waited_s": round(time.monotonic() - t0, 1)}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

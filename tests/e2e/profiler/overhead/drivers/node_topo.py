#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""GPU and NUMA topology of the node for MPI launch settings; prints one JSON line.

{"gpus": [{"index", "gpu_id", "bdf", "numa", "mem_bank_bytes"}], "numa_nodes": N, "vram_total": [...]}
GPUs in ROCr order (KFD topology nodes with SIMDs that this process can read, as ROCr counts them); numa from
/sys/bus/pci/devices/<bdf>/numa_node (-1 unknown);
mem_bank_bytes: the size of the GPU's first KFD memory bank (VRAM on a discrete GPU, the memory an APU may use);
vram_total: every DRM card's mem_info_vram_total (fallback when the KFD bank has no size).
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
import re

TOPO = Path("/sys/class/kfd/kfd/topology/nodes")


def props(p: Path) -> dict[str, int]:
    out = {}
    try:
        for line in p.read_text().splitlines():
            k, _, v = line.partition(" ")
            if v.strip().lstrip("-").isdigit():
                out[k] = int(v)
    except OSError:
        pass
    return out


def main() -> int:
    gpus = []
    for node in sorted((p for p in TOPO.glob("*") if p.name.isdigit()), key=lambda p: int(p.name)):
        pr = props(node / "properties")
        if pr.get("simd_count", 0) <= 0:
            continue
        loc, dom = pr.get("location_id", 0), pr.get("domain", 0)
        bdf = f"{dom:04x}:{loc >> 8:02x}:{(loc >> 3) & 31:02x}.{loc & 7:x}"
        try:
            numa = int(Path(f"/sys/bus/pci/devices/{bdf}/numa_node").read_text().strip())
        except (OSError, ValueError):
            numa = -1
        bank = props(node / "mem_banks" / "0" / "properties").get("size_in_bytes", 0)
        try:
            gid = (node / "gpu_id").read_text().strip() if (node / "gpu_id").exists() else ""
        except OSError:
            continue
        gpus.append({"index": len(gpus), "gpu_id": gid, "bdf": bdf, "numa": numa, "mem_bank_bytes": bank})
    numa_nodes = len([p for p in Path("/sys/devices/system/node").glob("node*") if re.fullmatch(r"node\d+", p.name)])
    vram = []
    for f in Path("/sys/class/drm").glob("card*/device/mem_info_vram_total"):
        with contextlib.suppress(OSError, ValueError):
            vram.append(int(f.read_text().strip()))
    print(json.dumps({"gpus": gpus, "numa_nodes": numa_nodes, "vram_total": sorted(vram)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

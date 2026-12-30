# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compute-partition state and switching for the CPX feature case. Each subcommand prints one PROFILER_NODE_RESULT line.

partition_driver.py state --rock R
    mode (the current_compute_partition values of every amdgpu device, distinct, space-separated), kfd_gpus (KFD
    nodes with SIMDs), rocr_gpus (GPU agents rocminfo lists), in_container.
partition_driver.py switch --rock R --mode M
    `amd-smi set -g all -C M` as root (node_helper privileged: root, else sudo -n, with only the named variables),
    then waits up to 120 s for every GPU to report M.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _node_helper_path  # puts the node_helper directory on sys.path
import privileged

NODE_HELPER = _node_helper_path.HELPER

MARKER = "PROFILER_NODE_RESULT "


def mode() -> str:
    vals = set()
    for f in glob.glob("/sys/bus/pci/drivers/amdgpu/*/current_compute_partition"):
        with contextlib.suppress(OSError):
            vals.add(Path(f).read_text().strip())
    return " ".join(sorted(vals))


def kfd_gpus() -> int:
    n = 0
    for p in glob.glob("/sys/class/kfd/kfd/topology/nodes/*/properties"):
        try:
            m = re.search(r"^simd_count (\d+)", Path(p).read_text(), re.M)
        except OSError:
            continue
        n += int(bool(m and int(m.group(1)) > 0))
    return n


def rocr_gpus(rock: str) -> int:
    env = {**os.environ, "LD_LIBRARY_PATH": f"{rock}/lib:{os.environ.get('LD_LIBRARY_PATH', '')}"}
    try:
        r = subprocess.run([f"{rock}/bin/rocminfo"], capture_output=True, text=True, env=env, timeout=120, check=False)
    except (OSError, subprocess.SubprocessError):
        return 0
    return len(re.findall(r"Device Type:.*GPU", r.stdout))


def in_container() -> bool:
    try:
        if subprocess.run(["systemd-detect-virt", "-c", "-q"], check=False).returncode == 0:
            return True
    except OSError:
        pass
    if Path("/.dockerenv").exists() or Path("/run/.containerenv").exists():
        return True
    try:
        return bool(re.search(r"/(docker|kubepods|containerd|lxc|libpod)", Path("/proc/1/cgroup").read_text()))
    except OSError:
        return False


def state(a) -> dict:
    return {"mode": mode(), "kfd_gpus": kfd_gpus(), "rocr_gpus": rocr_gpus(a.rock), "in_container": in_container()}


def switch(a) -> dict:
    lib = ":".join(x for x in (f"{a.rock}/lib", os.environ.get("LD_LIBRARY_PATH", "")) if x)  # amd-smi is Python
    env = {"LD_LIBRARY_PATH": lib, "PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    r = privileged.run_as_root([f"{a.rock}/bin/amd-smi", "set", "-g", "all", "-C", a.mode], env=env, timeout=600)
    for _ in range(60):
        if mode() == a.mode:
            return {"ok": True, "rc": r.returncode, "mode": mode()}
        time.sleep(2)
    return {"ok": False, "rc": r.returncode, "mode": mode(), "output": (r.stdout + r.stderr)[-2000:]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("state", "switch"))
    ap.add_argument("--rock", required=True)
    ap.add_argument("--mode", default="")
    a = ap.parse_args()
    print(MARKER + json.dumps(state(a) if a.step == "state" else switch(a)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

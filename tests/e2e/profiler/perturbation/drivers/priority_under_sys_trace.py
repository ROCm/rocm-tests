# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""An external queue-priority preemption test program without a profiler and under --sys-trace (node side).
Spec: src (the program's source file; its directory is on the include path), arch.

Built with hipcc -O2 -g -std=c++17 -pthread --offload-arch=<arch> -DCWSR_COMPILED_GFX="<arch>" -I<source dir>; run as
root (it reads KFD debugfs) with DEBUG_HIP_IGNORE_STREAM_PRIORITY=0 (HIP ignores stream priority otherwise), once bare
and once under rocprofv3 --sys-trace, 900 s each. The program prints `CWSR_VERDICT: <PASS|FAIL|SKIP_*> ...
prio_ratio=<x> [reason=<why>]`. Result: build status, each run's verdict, ratio and reason, and the count of rocprofv3's
queue-replacement warnings in the profiled run.
"""

from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

WARN = re.compile(r"replacing hsa_amd_queue_create queue|priority and CU[- ]mask from the descriptor are not preserved")


def verdict(path: str) -> dict:
    line = n.first_line(path, r"CWSR_VERDICT")
    m = re.search(r"CWSR_VERDICT: (\S*)", line)
    return {
        "verdict": m.group(1) if m else "",
        "ratio": n.field(line, "prio_ratio"),
        "reason": (re.search(r"reason=(\S*)", n.read(path)) or [None, ""])[1],
    }


def main() -> None:
    s = n.spec()
    w, src, arch = s["work"], s["src"], s["arch"]
    exe = f"{w}/t04"
    rc = n.run(
        [
            f"{s['rock_dir']}/bin/hipcc",
            "-O2",
            "-g",
            "-std=c++17",
            "-pthread",
            f"--offload-arch={arch}",
            f'-DCWSR_COMPILED_GFX="{arch}"',
            "-isystem",
            f"{s['rock_dir']}/include",
            f"-I{os.path.dirname(src)}",
            "-o",
            exe,
            src,
        ],
        f"{w}/build.log",
        900,
    )
    if rc != 0:
        n.emit({"build_rc": rc, "build_tail": n.read(f"{w}/build.log")[-1500:]})
        return
    env = {"DEBUG_HIP_IGNORE_STREAM_PRIORITY": "0"}
    out = {"build_rc": 0}
    for tag, pre in (("bare", []), ("sys", [s["rocprofv3"], "--sys-trace", "-d", f"{w}/t", "-o", "run", "--"])):
        cmd, renv = n.as_root(["timeout", "900", *pre, exe], env)
        out[f"{tag}_rc"] = n.run(cmd, f"{w}/{tag}.log", 960, env=renv)
        out[tag] = verdict(f"{w}/{tag}.log")
    out["warnings"] = len(WARN.findall(n.read(f"{w}/sys.log")))
    n.chown_back(f"{w}/t")
    n.drop(f"{w}/t")
    n.log(str(out))
    n.emit(out)


if __name__ == "__main__":
    main()

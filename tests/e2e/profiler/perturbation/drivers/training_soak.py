# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Long pre-training run with periodic profiling windows (node side). Spec: python, workloads, ranks, model, seconds,
every, hf_env (the model config's offline cache and revision variables).

workloads/llm_soak.py under torchrun on `ranks` GPUs, every rank under rocprofv3 --kernel-trace --marker-trace
--selected-regions --output-format csv (per-pid output; rocprofv3 records only inside the ROCTx windows), limited to the
duration + 1 h. Result: exit code, ranks with kernel records, the torch.profiler traces' TRACES line, and rank 0's WIN
and SOAK lines.
"""

from __future__ import annotations

import os
import random
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n


def main() -> None:
    s = n.spec()
    w = s["work"]
    t, tp = f"{w}/t", f"{w}/tp"
    n.drop(t, tp)
    os.makedirs(tp)
    pre = [
        s["rocprofv3"],
        "--kernel-trace",
        "--marker-trace",
        "--selected-regions",
        "--output-format",
        "csv",
        "-d",
        f"{t}/%pid%",
        "-o",
        "run",
        "--",
    ]
    port = str(29900 + random.randrange(90))  # nosec B311 - a free port, not security
    cmd = [
        s["python"],
        "-m",
        "torch.distributed.run",
        "--nproc_per_node",
        str(s["ranks"]),
        "--master_port",
        port,
        "--no-python",
        *pre,
        s["python"],
        f"{s['workloads']}/llm_soak.py",
        s["model"],
        str(int(s["seconds"])),
        str(s["every"]),
    ]
    rc = n.run_tail(
        cmd,
        f"{w}/soak.log",
        float(s["seconds"]) + 3600,
        r"^(WIN|SOAK)",
        env={"WORKLOAD_TPROF_DIR": tp, **s.get("hf_env", {})},
    )
    r = subprocess.run(
        [s["python"], f"{s['workloads']}/count_torch_traces.py", tp], capture_output=True, text=True, timeout=600
    )
    text = n.read(f"{w}/soak.log").splitlines()
    out = {
        "rc": rc,
        "ranks_with_kernels": n.ranks_with_kernels(t),
        "traces": next((x for x in r.stdout.splitlines() if x.startswith("TRACES")), ""),
        "win": [x for x in text if x.startswith("WIN ")],
        "soak": [x for x in text if x.startswith("SOAK ")],
    }
    n.drop(t)
    n.emit(out)


if __name__ == "__main__":
    main()

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""GPU clock and power while a profiled process holds the GPU idle (node side). Spec: bin (opt_app), gpu, modes,
pcs_opts.

`opt_app idle 10` runs one kernel, sleeps 10 s holding the GPU, runs one more. 2 s into the sleep amd-smi samples the
gfx clock and socket power 12 times (0.5 s apart), selecting the GPU by PCI address (amd-smi numbers GPUs in its own
order). Result per mode: median clock (MHz) and power (W), and the opt_app HIPFAIL checks. Another process with memory
or queues on the GPU would set its clock: the driver first waits up to 30 s for none (idle_wait_left).
"""

from __future__ import annotations

import json
import os
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n


def sample(bdf: str, out_path: str) -> None:
    with open(out_path, "w") as fh:
        for _ in range(12):
            try:
                r = subprocess.run(
                    ["amd-smi", "metric", "-g", bdf, "-p", "-c", "--json"], capture_output=True, text=True, timeout=60
                )
                fh.write(r.stdout)
            except (OSError, subprocess.SubprocessError):
                pass
            time.sleep(0.5)


def medians(path: str):
    c, p = [], []
    for blob in re.findall(r"\[\s*\{.*?\}\s*\]", n.read(path), re.S):
        try:
            d = json.loads(blob)[0]
        except (ValueError, IndexError, KeyError):
            continue
        g = d.get("clock", {}).get("gfx_0", {}).get("clk", {})
        g = g.get("value") if isinstance(g, dict) else g
        w = d.get("power", {}).get("socket_power", {})
        w = w.get("value") if isinstance(w, dict) else w
        if isinstance(g, (int, float)):
            c.append(g)
        if isinstance(w, (int, float)):
            p.append(w)
    return (round(statistics.median(c)) if c else None), (round(statistics.median(p)) if p else None)


def main() -> None:
    s = n.spec()
    w, g = s["work"], s["gpu"]
    out = {"idle_wait_left": n.wait_idle_gpu(g, 30)}
    if out["idle_wait_left"]:
        n.emit(out)
        return
    bdf = n.gpu_bdf(g)
    out.update(bdf=bdf, modes={}, opt_app=[], runs=[])
    for m in s["modes"]:
        o = {"kernel": ["--kernel-trace"], "pmc": ["--pmc", "SQ_WAVES"], "pcs": s["pcs_opts"]}.get(m)
        pre = [] if o is None else [s["rocprofv3"], *o, "-d", f"{w}/t_{m}", "-o", "run", "--"]
        lg = f"{w}/{m}.log"
        p = n.start([*pre, s["bin"], "idle", "10"], lg)
        n.wait_for(lg, r"IDLE_START", 30, p)
        time.sleep(2)
        sample(bdf, f"{w}/{m}.metrics")
        rc = n.wait(p, 600)
        out["runs"].append({"rc": rc, "profiled": m != "none", "where": m, "text": n.read(lg)[-4000:]})
        args = [] if m == "none" else ["idle", "10"]
        out["opt_app"].append(n.opt_app_check(lg, m, s["bin"], args))
        clk, pw = medians(f"{w}/{m}.metrics")
        out["modes"][m] = {"clk": clk, "power": pw}
        n.log(f"mode={m} idle_gfx_MHz={clk} power_W={pw}")
        n.drop(f"{w}/t_{m}")
    n.emit(out)


if __name__ == "__main__":
    main()

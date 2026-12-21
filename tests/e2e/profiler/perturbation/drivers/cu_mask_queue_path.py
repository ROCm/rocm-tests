# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""CU masks under each rocprofv3 queue path (node side). Spec: bin (cumask_filter_bench), mask_cus, cus, modes.

Per mode (none, kernel, sys, hip_runtime, pmc): `cumask_filter_bench cumask` 3 times with MASK_CUS (stream mask:
masked/unmasked time ratio), then `cumask_filter_bench envmask` twice each with no mask, ROC_GLOBAL_CU_MASK (only up
to 32 CUs) and HSA_CU_MASK for the first mask_cus CUs (full-stream time). Result: the ratios and times per mode, the
count of profiler warning lines about CU masks or queue replacement per mode, the first console line of each
unprofiled process-wide-mask run.
"""

from __future__ import annotations

import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

OPTS = {
    "none": None,
    "kernel": ["--kernel-trace"],
    "sys": ["--sys-trace"],
    "hip_runtime": ["--hip-runtime-trace"],
    "pmc": ["--pmc", "SQ_WAVES"],
}
WARN = re.compile(r"^[WE][0-9]{4} .*(cu.?mask|queue.*replac)", re.I | re.M)


def prefix(s: dict, mode: str, d: str) -> list:
    return [] if OPTS[mode] is None else [s["rocprofv3"], *OPTS[mode], "-d", d, "-o", "run", "--"]


def last(path: str, key: str):
    v = re.findall(rf"{key}=([0-9.]+)", n.read(path))
    return float(v[-1]) if v else None


def main() -> None:
    s = n.spec()
    w, mc, cus = s["work"], int(s["mask_cus"]), int(s["cus"])
    out = {"stream": {}, "env": {}, "warnings": {}, "first_line": {}, "runs": []}

    def judged(rc: int, mode: str, where: str, lg: str) -> None:
        out["runs"].append({"rc": rc, "profiled": mode != "none", "where": where, "text": n.read(lg)[-4000:]})

    for m in s["modes"]:
        p = prefix(s, m, f"{w}/t_{m}")
        out["stream"][m] = []
        for r in (1, 2, 3):
            lg = f"{w}/{m}.{r}.log"
            judged(n.run([*p, s["bin"], "cumask"], lg, 300, env={"MASK_CUS": mc}), m, f"{m}.cumask.{r}", lg)
            out["stream"][m].append(last(lg, "ratio"))
        out["warnings"][m] = sum(len(WARN.findall(n.read(f"{w}/{m}.{r}.log"))) for r in (1, 2, 3))
        n.log(f"mode={m} ratios={out['stream'][m]} warnings={out['warnings'][m]}")
        n.drop(f"{w}/t_{m}")
    hexmask = hex((1 << mc) - 1)
    for m in s["modes"]:
        p = prefix(s, m, f"{w}/e_{m}")
        for v in ("plain", "roc_global", "hsa"):
            if v == "roc_global" and mc > 32:
                continue
            env = {"GRID_CUS": cus, "MASK_CUS": mc}
            if v == "roc_global":
                env["ROC_GLOBAL_CU_MASK"] = hexmask
            elif v == "hsa":
                env["HSA_CU_MASK"] = f"0:0-{mc - 1}"
            key = f"{m}.{v}"
            out["env"][key] = []
            for r in (1, 2):
                lg = f"{w}/env_{m}_{v}.{r}.log"
                judged(n.run([*p, s["bin"], "envmask"], lg, 300, env=env), m, f"{m}.{v}.envmask.{r}", lg)
                out["env"][key].append(last(lg, "full_stream_ms"))
            if m == "none":
                out["first_line"][v] = next((x for x in n.read(f"{w}/env_none_{v}.1.log").splitlines() if x), "")[:160]
            n.log(f"env {key}: {out['env'][key]}")
        n.drop(f"{w}/e_{m}")
    n.emit(out)


if __name__ == "__main__":
    main()

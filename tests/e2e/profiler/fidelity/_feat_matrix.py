# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The feature-matrix runs of the CPX and SR-IOV guest cases (drivers/feat_matrix.py) and their parsing. The spm_ok
configuration starts an SPM session: ``with_spm_budget`` takes one session of the shared per-boot SPM budget
(``ProfilerNode.spm_budget``) before each matrix run that includes it, and leaves it out when the budget is used up."""

from __future__ import annotations

import json
import re

from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import DRIVERS
from tests.e2e.profiler.fidelity.drivers.feat_matrix import SPM_OK, unsupported

CFGS = [
    "kt",
    "hip",
    "hip_runtime",
    "hsa",
    "marker",
    "copy",
    "alloc",
    "scratch",
    "graph",
    "event",
    "kfd",
    "runtime",
    "sys",
    "pmc",
    "pcs_1ms",
    "att",
    "spm_ok",
    "c_pmc_kt",
    "c_pcs_kt",
]
SPM_CFG = "spm_ok"
ROW = re.compile(r"^feat (\S+) rc=(-?\d+) .*?files\[(.*?)\] kernels\[(.*?)\]", re.M)


def feat_matrix(ctx: CaseContext, out: str, gpus: str, names=CFGS, label: str = "feat_matrix") -> str:
    """Output of the matrix on `gpus` (ROCR_VISIBLE_DEVICES of every run)."""
    rr = ctx.run(
        [
            ctx.node.python,
            ctx.staged_path(DRIVERS, "feat_matrix.py"),
            "--rocprofv3",
            ctx.rocprofv3,
            "--app",
            ctx.binaries["feat_app"],
            "--out",
            out,
            "--gpus",
            gpus,
            "--hw-profile",
            json.dumps(ctx.hw()),
            *names,
        ],
        cwd=ctx.work,
        timeout=600 * (len(names) + 1),
        label=label,
        no_core=False,
    )
    return rr.output or ""


def rows(text: str) -> dict[str, tuple[int, str, str]]:
    """{config: (rc, files, kernels)} of the matrix lines."""
    return {m.group(1): (int(m.group(2)), m.group(3), m.group(4)) for m in ROW.finditer(text or "")}


def with_spm_budget(ctx: CaseContext, names, note: str) -> tuple[list[str], str]:
    """(configurations to run, '' or why spm_ok is left out). When *names* has spm_ok and the GPU supports SPM (the
    matrix would run it), one session of the per-boot SPM budget is taken first; a used-up budget, or a budget file
    that cannot be written, leaves spm_ok out."""
    names = list(names)
    if SPM_CFG not in names or unsupported(SPM_OK, {}, ctx.hw()):
        return names, ""
    b = ctx.node.spm_budget("take", note)
    ctx.log(f"SPM budget for spm_ok ({note}): {b}")
    if b.get("ok"):
        return names, ""
    why = b.get("error") or f"the SPM session budget of this boot is used ({b.get('count')}/{b.get('max')})"
    return [n for n in names if n != SPM_CFG], f"{SPM_CFG} not run: {why} (container_local={b.get('container_local')})"

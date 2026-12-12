# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""The feature-matrix runs of the CPX and SR-IOV guest cases (drivers/feat_matrix.py) and their parsing."""

from __future__ import annotations

import json
import re

from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler.fidelity._util import DRIVERS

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

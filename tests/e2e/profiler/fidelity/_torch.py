# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Preconditions of the fidelity sub-area's PyTorch cases: the area's one PyTorch rule (``_torch_env``)."""

from __future__ import annotations

from tests.common.profiler.verdict import Verdict
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._torch_env import torch_precondition


def torch_preconditions(ctx: CaseContext, extra: str = "") -> Verdict | None:
    """None when the PyTorch environment can run the case, else the area's verdict (``_torch_env.torch_precondition``):
    no PyTorch or not a ROCm build UNSUPPORTED, a broken import or a ROCm PyTorch without a GPU INFRA_ERROR, another HIP
    than the profiler's (or not verifiable) UNSUPPORTED; *extra* import-time code that names a module or attribute the
    installed version lacks UNSUPPORTED, any other failure of it INFRA_ERROR. The perturbation sub-area uses it too."""
    return torch_precondition(ctx, ("torch",), extra)

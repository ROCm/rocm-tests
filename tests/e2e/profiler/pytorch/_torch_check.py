# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PyTorch preconditions of the PyTorch sub-area: the area's one rule (``tests/e2e/profiler/_torch_env.py``), shared by
every sub-area. Outcomes:

  a module the case needs is not installed, or torch is not a ROCm build     UNSUPPORTED (TEST PLATFORM)
  an import raises (not a missing module), the probe crashes, or a ROCm       INFRA_ERROR (the environment is broken)
  torch sees no GPU
  torch's HIP and the --rock-dir HIP differ, or neither can be compared       UNSUPPORTED, with both versions or why

How the stack check was decided is in ``TorchPre.stack`` (``stack_note``).
"""

from __future__ import annotations

from tests.e2e.profiler._torch_env import (
    PROBE,
    TorchPre,
    check,
    classify,
    compare_versions,
    parse_version,
    stack_note,
    torch_precondition,
)

__all__ = [
    "PROBE",
    "TorchPre",
    "check",
    "classify",
    "compare_versions",
    "parse_version",
    "stack_note",
    "torch_precondition",
]

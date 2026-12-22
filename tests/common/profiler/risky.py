# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Per-case opt-in for risky profiler cases, on top of ``@pytest.mark.gpu_state.mutating``.

``--gpu-state-mutations=allow`` lets every mutating test run; a risky profiler case (host suspend, a step that can
reset GPUs) also needs its own id in ``ROCM_TEST_PROFILER_ALLOW_RISKY`` (comma list; ``all`` = every case).
"""

from __future__ import annotations

import os

import pytest

ENV = "ROCM_TEST_PROFILER_ALLOW_RISKY"


def risky_allowed(case_id: str, value: str | None = None) -> bool:
    v = os.environ.get(ENV, "") if value is None else value
    names = {x.strip() for x in v.split(",") if x.strip()}
    return "all" in names or case_id in names


def require_risky_allowed(case_id: str, what: str) -> None:
    """Skip unless the case is named in ROCM_TEST_PROFILER_ALLOW_RISKY."""
    if not risky_allowed(case_id):
        pytest.skip(f"risky case ({what}): set {ENV}={case_id} (or {ENV}=all) on a host reserved for it")

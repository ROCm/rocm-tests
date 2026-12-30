# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""HIP graph + profiler stability suite on the ROCm torch and rocm[devel] wheels.

The job reserves every GPU on the node, so the suite sees all of them.
Directory profile ``tests/e2e/hip_runtime`` injects ``layer.runtime``,
``ci.nightly``, ``e2e.stack`` and ``os.linux``. ``runtime.*`` is declared on each test.
"""

from __future__ import annotations

import pytest

pytestmark = [pytest.mark.hw.multi_gpu, pytest.mark.gpu_count("ALL")]


@pytest.mark.runtime.medium
def test_hip_graph_profiler_wheel_setup(hgp_stage_failure: None) -> None:
    assert hgp_stage_failure is None


@pytest.mark.runtime.medium
def test_hip_graph_profiler_wheel(hgp_case_failure: str | None) -> None:
    assert hgp_case_failure is None, hgp_case_failure


@pytest.mark.runtime.medium
def test_hip_graph_profiler_wheel_overall(hgp_verdict_failure: str | None) -> None:
    assert hgp_verdict_failure is None, hgp_verdict_failure

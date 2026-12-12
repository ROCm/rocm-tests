# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_defect_regressions.py -- Profiler defect-regression cases (rocprofv3, rocprofiler-sdk, torch.profiler, Proton).

Validates:
    1. rocprofv3 with an unwritable temporary-file directory keeps every record or refuses the run up front, and
       rocprofv3 --doctor reports the problem (rpo_364).
    2. Kernels launched from another thread under --selected-regions all run and none hangs (rpo_365).
    3. A live attach records kernels on queues created after the attach (rpo_366).
    4. A fork child that ends normally leaves its parent's HIP API records intact (rpo_370).
    5. An attach does not crash a target whose other thread reads the environment (rpo_371).
    6. A full thread-trace buffer is reported; a small one does not abort the application (rpo_372).
    7. rocprofv3, Proton and torch.profiler keep recording after a late Triton Proton import (rpo_373).
    8. A process exits cleanly after a late Triton Proton import (rpo_374).
    9. A target exiting during its attach-session detach output keeps its output and does not abort (rpo_375).
    10. HIP ROC_GLOBAL_CU_MASK runs kernels on the same CUs as HSA_CU_MASK for the same CUs (rpo_376).
    11. rocprofiler-sdk's SQ_WAVES description mentions restored waves and makes no false sum claim (rpo_377).
    12. torch.profiler records GPU kernels and copies on a host suspended since boot (rpo_378; the gated variant
        suspends the host first).

Every case checks its workload without any profiler first (a failure there is INFRA_ERROR), then judges each profiled
run against that reference. Known product defects become xfail with a plain-English description; any other failure
fails the test.

Programs compiled via CMake from:
    tests/e2e/profiler/src/ (src/CMakeLists.txt, built once per session for --gpu-arch); each case's entry in
    _constants.py names the programs it runs. Node-side Python tools come from the same directory.

Program output location:
    output/test-binaries/profiler/build/<program>

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/profiler/:
    hw.gpu, layer.debug_stack, ci.weekly, e2e.stack, os.linux

Explicit markers (per case, in the parameter list):
    runtime.fast / runtime.medium, ci.nightly (unprivileged single-GPU cases), gpu_state.mutating (risky case)
"""

from __future__ import annotations

import pytest

from tests.e2e.profiler._constants import CASES, ProfilerCase
from tests.e2e.profiler._runner import run_case


def _param(case: ProfilerCase):
    marks = [getattr(pytest.mark.runtime, case.runtime)]
    if case.ci == "nightly":
        marks.append(pytest.mark.ci.nightly)
    if case.risky:
        marks.append(pytest.mark.gpu_state.mutating)
    return pytest.param(case, id=case.id, marks=marks)


@pytest.mark.parametrize("case", [_param(c) for c in CASES if not c.torch])
def test_profiler_defect_regression(case: ProfilerCase, risky_gate, profiler_ctx) -> None:
    """One defect-regression case with the area's test programs."""
    run_case(profiler_ctx)


@pytest.mark.parametrize("case", [_param(c) for c in CASES if c.torch])
def test_profiler_defect_regression_torch(
    case: ProfilerCase, risky_gate, require_torch, torch_python: str, profiler_ctx
) -> None:
    """One defect-regression case with a PyTorch workload (provisioned PyTorch environment)."""
    profiler_ctx.torch_python = torch_python
    run_case(profiler_ctx)

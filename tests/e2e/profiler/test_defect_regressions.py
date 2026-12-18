# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_defect_regressions.py -- Profiler defect-regression cases (rocprofv3, rocprofiler-sdk, torch.profiler, Proton).

Validates:
    1. A device-wide counting session and rocprofv3 --pmc users on one GPU all count correctly or report the
       conflict (rpo_301).
    2. Consecutive-kernel thread trace on a multi-GPU node neither crashes nor resets a GPU (rpo_302, risky).
    3. Thread-trace kernel selection traces exactly the documented dispatches and reports invalid input (rpo_303).
    4. --att-gpu-index counts GPUs in node order like ROCR_VISIBLE_DEVICES (rpo_304).
    5. A small kernel forced onto the traced CU is traced completely; an absent target CU is reported (rpo_305).
    6. Perfetto counter output stays linear in the dispatch count and keeps every dispatch's value (rpo_306).
    7. rocprof-compute's Total Wavefronts metric counts the waves of every HIP stream (rpo_307).
    8. A large rocSOLVER job under --kernel-trace --pmc completes with a correct result (rpo_308).
    9. SPM options are refused up front or produce data; SPM samples every dispatch (rpo_309, risky).
    10. hipModuleUnload does not wait for an unrelated running kernel under a profiler (rpo_351).
    11. Children forked during rocprofv3's flush after a termination signal do not stay behind (rpo_352).
    12. rocprofv3 with an unwritable temporary-file directory keeps every record or refuses the run up front, and
        rocprofv3 --doctor reports the problem (rpo_364).
    13. Kernels launched from another thread under --selected-regions all run and none hangs (rpo_365).
    14. A live attach records kernels on queues created after the attach (rpo_366).
    15. A fork child that ends normally leaves its parent's HIP API records intact (rpo_370).
    16. An attach does not crash a target whose other thread reads the environment (rpo_371).
    17. A full thread-trace buffer is reported; a small one does not abort the application (rpo_372).
    18. rocprofv3, Proton and torch.profiler keep recording after a late Triton Proton import (rpo_373).
    19. A process exits cleanly after a late Triton Proton import (rpo_374).
    20. A target exiting during its attach-session detach output keeps its output and does not abort (rpo_375).
    21. HIP ROC_GLOBAL_CU_MASK runs kernels on the same CUs as HSA_CU_MASK for the same CUs (rpo_376).
    22. rocprofiler-sdk's SQ_WAVES description mentions restored waves and makes no false sum claim (rpo_377).
    23. torch.profiler records GPU kernels and copies on a host suspended since boot (rpo_378; the gated variant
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
    runtime.fast / medium / soak, ci.nightly (unprivileged single-GPU cases), hw.multi_gpu + gpu_count (cases that
    need two GPUs or the whole node), gpu_state.mutating (risky cases)
"""

from __future__ import annotations

import pytest

from tests.e2e.profiler._constants import CASES, ProfilerCase
from tests.e2e.profiler._runner import run_case


def _param(case: ProfilerCase):
    marks = [getattr(pytest.mark.runtime, case.runtime)]
    if case.gpus != 1:
        marks += [pytest.mark.hw.multi_gpu, pytest.mark.gpu_count(case.gpus)]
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

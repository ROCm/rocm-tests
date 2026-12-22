# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_perturbation.py -- Profiler perturbation and stability cases (rocprofv3, rocprofiler-sdk, torch.profiler).

Validates:
    1. Per-dispatch counters of two --pmc processes on one GPU match the solo value, apart from preempted dispatches
       that count their restored waves (rpo_12).
    2. HIP stream CU masks and ROC_GLOBAL_CU_MASK keep their effect under every rocprofv3 queue path (rpo_13).
    3. hipDeviceScheduleBlockingSync waits keep sleeping under kernel and system trace (rpo_19).
    4. The idle GPU clock under --pmc, kernel trace and PC sampling is measured against the unprofiled idle clock
       (rpo_21, measurement).
    5. A profiled run stopped by SIGTERM or SIGINT exits and keeps its trace; SIGKILL exits (rpo_23).
    6. Counter values under hardware-queue oversubscription are right or explained by preemption (rpo_39).
    7. More than 256 pending commands per queue are traced completely on the queue-replacement path (rpo_56).
    8. Fork-without-exec children exit under kernel trace, system trace and --pmc (rpo_94).

Every case runs its workload's reference (no profiler) where the oracle needs one; a workload that fails there is
INFRA_ERROR. Known product defects become xfail with a plain-English description; any other failure fails the test.
Each case's commands run in a node-side driver (drivers/) under the area's run wrapper (own session, process-group kill
on timeout, wait for the GPU to be released).

Programs compiled via CMake from:
    tests/e2e/profiler/src/ (src/CMakeLists.txt, built once per session for --gpu-arch): attach_target,
    cumask_filter_bench, event_wait_bench, gpu_visibility, hip_mem_probe, opt_app, pmc_fixed, s07_pending,
    stream_cycle_repro, and solver_big where rocSOLVER and rocBLAS are installed. The node-side drivers and Python
    workloads are staged from tests/e2e/profiler/perturbation/drivers/ and workloads/.

Program output location:
    output/test-binaries/profiler/build/<program>

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/profiler/:
    hw.gpu, layer.debug_stack, ci.weekly, e2e.stack, os.linux

Explicit markers (per case, in the parameter list):
    runtime.fast / medium / soak, ci.nightly (unprivileged single-GPU cases of a few minutes), hw.multi_gpu +
    gpu_count (cases that need two GPUs or the whole node), gpu_state.mutating (risky cases)
"""

from __future__ import annotations

import pytest

from tests.e2e.profiler._constants import ProfilerCase
from tests.e2e.profiler._runner import run_case
from tests.e2e.profiler._subarea import case_params
from tests.e2e.profiler.perturbation._cases import CASES


@pytest.mark.parametrize("case", case_params(CASES, torch=False))
def test_profiler_perturbation(case: ProfilerCase, risky_gate, profiler_ctx) -> None:
    """One perturbation or stability case with the area's test programs."""
    run_case(profiler_ctx)


@pytest.mark.parametrize("case", case_params(CASES, torch=True))
def test_profiler_perturbation_torch(
    case: ProfilerCase, risky_gate, require_torch, torch_python: str, profiler_ctx
) -> None:
    """One perturbation or stability case with a PyTorch workload (provisioned PyTorch environment)."""
    profiler_ctx.torch_python = torch_python
    run_case(profiler_ctx)

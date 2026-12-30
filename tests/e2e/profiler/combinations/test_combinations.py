# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_combinations.py -- rocprofv3 feature combinations and profiling recipes (one case per combination).

Validates:
    1. Every rocprofv3 option of a maximal combination (MX1-MX18) produces complete, correct records in every
       requested output format, checked against the workload's known counts: kernels per name, copies, ROCTx ranges,
       HIP graph launches and events, allocations, library API calls (RCCL, hipFILE, rocDecode, rocJPEG, rocSHMEM,
       OMPT, Kokkos), KFD page faults, counters per selected dispatch with exact SQ_WAVES, thread-trace dispatches per
       filter and iteration range, PC samples, SPM samples, summaries, naming, agent numbering, MPI rank files,
       attach records (rpo_311-rpo_328).
    2. Stand-alone checks: information commands, counters with collection periods, benchmark modes, SPM units, the
       one-pass counter limit; the risky ones (consecutive-kernel thread trace, PC sampling with counters,
       --att-no-intercept with every SE) only with their own opt-in (rpo_329-rpo_336).
    3. Every refused pair of options is refused with a message, without starting the application and without an
       abort (rpo_337).
    4. The profiling recipes users run answer their question correctly: summary and statistics equal the trace, copy
       directions and bytes, kernel-to-API correlation, region of interest on every GPU, counter deep dive with
       kernel replay, PC-sampling hot spots, Perfetto and OTF2 export, PyTorch step attribution (rpo_341-rpo_349).
    5. Tracing, counters, thread trace, selected regions, PC sampling and SPM on every GPU of the node, in shuffled
       GPU order: exact counts per GPU (rpo_310, risky).

Every combination runs its workload without the profiler first (a failure there is INFRA_ERROR), then under
rocprofv3; the GPU-side state (KFD processes left, kernel-log GPU faults) is checked after each profiled run. Known
product defects become xfail with a plain-English description; any other failure fails the test.

Programs compiled via CMake from:
    tests/e2e/profiler/src/ (src/CMakeLists.txt, built once per session for --gpu-arch): feat_app, combo_mgpu,
    attach_target, libpreload_probe.so, and hipfile_roundtrip, omp_app, rccl_allreduce and rocshmem-demo where the
    ROCm install has what they need (the build skips them otherwise; their cases then skip). The node-side
    runner and checkers are staged from tests/e2e/profiler/combinations/drivers/. External applications are used
    only when installed (LAMMPS with Kokkos HIP for MX11, through ROCM_TEST_PROFILER_LAMMPS; the test writes its
    input deck).

Program output location:
    output/test-binaries/profiler/build/<program>

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/profiler/:
    hw.gpu, layer.debug_stack, ci.weekly, e2e.stack, os.linux

Explicit markers (per case, in the parameter list):
    runtime.fast / medium, ci.nightly (unprivileged single-GPU cases of a few minutes), hw.multi_gpu + gpu_count
    (two-GPU workloads and the whole-node workload), gpu_state.mutating (risky cases)
"""

from __future__ import annotations

import pytest

from tests.e2e.profiler._runner import run_case
from tests.e2e.profiler._subarea import case_params
from tests.e2e.profiler.combinations._cases import CASES, ComboCase


@pytest.mark.parametrize("case", case_params(CASES, torch=False))
def test_profiler_combination(case: ComboCase, risky_gate, profiler_ctx) -> None:
    """One rocprofv3 feature combination or profiling recipe."""
    run_case(profiler_ctx)


@pytest.mark.parametrize("case", case_params(CASES, torch=True))
def test_profiler_combination_torch(
    case: ComboCase, risky_gate, require_torch, torch_python: str, profiler_ctx
) -> None:
    """A profiling recipe with a PyTorch workload (provisioned PyTorch environment)."""
    profiler_ctx.torch_python = torch_python
    run_case(profiler_ctx)

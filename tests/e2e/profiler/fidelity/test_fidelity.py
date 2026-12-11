# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_fidelity.py -- Profiler fidelity and measurement cases (rocprofv3, rocprofiler-sdk, rocprof-sys, torch.profiler).

Validates:
    1. Every kernel and copy of a known-count workload is recorded under kernel, system and inline system trace
       (rpo_10), in every output format, with PC samples in rocpd as in CSV (rpo_11).
    2. Spawned children are profiled with per-process output; children ending with _exit and fork-without-exec
       children are reported (rpo_15); a child with a cleaned environment runs unprofiled (rpo_25); children of a
       parent with the profiler loaded but idle behave as with the SDK off (rpo_26).
    3. Perfetto options reach the tool and a full Perfetto buffer loses nothing without a report (rpo_16, rpo_17).
    4. Nested ROCTx resume/pause windows follow --selected-regions-ref-count (rpo_18).
    5. HIP-graph kernel, copy, memset and event nodes are all recorded across 100 updated replays (rpo_22).
    6. 500,000 tiny kernels from one thread are all recorded (rpo_27).
    7. PC samples arrive at the requested interval, exit and new processes do not wait for a long interval, huge
       intervals are refused or honoured (rpo_28); they come from every XCC and from recorded dispatches (rpo_37).
    8. KFD page-fault records match the driver's count under a fault storm (rpo_29) and with unified memory (rpo_95);
       rocprof-sys writes KFD records (rpo_41).
    9. Thread trace decodes across preemption by a neighbour process (rpo_38).
    10. Harness checks: baseline against baseline does not differ (rpo_43); a hang is detected with stacks (rpo_44).
    11. Measurements: interrupts per kernel (rpo_20), container image profiler environment (rpo_24), host memory per
        mode (rpo_58), output write cost (rpo_59), host memory growth per traced call (rpo_60), launch cost per
        submitting thread (rpo_61), profiled processes per node (rpo_62).
    12. torch.profiler and rocprof-sys in one process both record GPU work (rpo_50); a known-bad ROCm 7.2.0
        environment makes the graph completeness check fail (rpo_73).
    13. A discard-policy tool buffer reports every dropped record (rpo_65); rocSHMEM API calls are traced on two ranks
        (rpo_71).
    14. The feature set gives the same records in CPX as in SPX (rpo_72, risky) and inside an SR-IOV guest produces
        data or an error (rpo_93).
    15. vLLM decode through large GPU graphs records the same kernels per step on every tensor-parallel worker within
        the kernel-trace latency limit (rpo_80).

Every case checks its workload without any profiler first where the oracle compares against it (a failure there is
INFRA_ERROR), then judges each profiled run. Known product defects become xfail with a plain-English description;
findings that are documented behaviour or not yet confirmed as defects are reported and pass; any other failure fails
the test. Measurement cases pass when every configuration was measured and report their numbers as metrics.

Programs compiled via CMake from:
    tests/e2e/profiler/src/ (src/CMakeLists.txt, built once per session for --gpu-arch): feat_app, opt_app,
    api_overhead_bench, graph_nodes, mp_children, stream_cycle_repro, um_app, libdiscard_client.so, and
    rocshmem-demo where the ROCm install has its source. The node-side drivers are staged from
    tests/e2e/profiler/fidelity/drivers/.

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

from tests.e2e.profiler._constants import ProfilerCase
from tests.e2e.profiler._runner import run_case
from tests.e2e.profiler._subarea import case_params
from tests.e2e.profiler.fidelity._cases import CASES


@pytest.mark.parametrize("case", case_params(CASES, torch=False))
def test_profiler_fidelity(case: ProfilerCase, risky_gate, profiler_ctx) -> None:
    """One fidelity or measurement case with the area's test programs."""
    run_case(profiler_ctx)


@pytest.mark.parametrize("case", case_params(CASES, torch=True))
def test_profiler_fidelity_torch(
    case: ProfilerCase, risky_gate, require_torch, torch_python: str, profiler_ctx
) -> None:
    """One fidelity case with a PyTorch workload (provisioned PyTorch environment)."""
    profiler_ctx.torch_python = torch_python
    run_case(profiler_ctx)

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""test_coverage.py -- rocprofv3 and ROCm profiling-tool feature coverage on known-count workloads.

Validates:
1. Every rocprofv3 tracing domain, counter, PC-sampling, thread-trace and SPM option on its own, in pairs and in every
   output format records the counts the workload launched, or is refused before the application starts.
2. Output post-processing (rocpd convert, summary, merge, query), rocprof-compute and rocprof-sys modes, and two tools
   in one process run to their end with output.
3. Remaining rocprofv3 options (kernel naming and filters, agent numbering, SDK library selection, thread-trace
   options, OMPT, rocDecode and rocJPEG tracing) behave as documented.
4. HIP graph replays, processes ending inside collection-period windows, child processes and co-dependent kernels
   keep their records, exit by themselves and run like without the profiler.
5. Counters stay right next to other processes: device-level counting sessions, an unprofiled neighbour's L2 traffic,
   neighbours that start and exit processes (preempted dispatches), PC sampling in two processes.
6. Live attach and detach: capture, repeated cycles, process trees, missing permission, counters by attach, a target
   killed during the capture, attach during a full-node all-reduce.
7. Full-node and partition scenarios: collection periods during RCCL all-reduce, RCCL bandwidth per mode, one profiled
   process per partition, record attribution per partition.
8. Window APIs in PyTorch: the ROCTx window holds exactly its kernels.
9. Cost and driver-side observations per profiler mode are reported (driver calls, interrupts, footprint, CPU time,
   CU occupancy, evictions, per-call and per-module-load cost).

Programs compiled via CMake from:
    tests/e2e/profiler/src/ (src/CMakeLists.txt, built once per session for --gpu-arch): the known-count programs
    (feat_app, opt_app, graph_bench and others); each case's entry in the case tables names the programs it runs.
    The node-side drivers are staged from tests/e2e/profiler/coverage/drivers/.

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

from tests.e2e.profiler._runner import run_case
from tests.e2e.profiler._subarea import case_params
from tests.e2e.profiler.coverage._all import CASES


@pytest.mark.parametrize("case", case_params(CASES, torch=False))
def test_profiler_coverage(case, risky_gate, profiler_ctx, lab_cache) -> None:
    """One feature-coverage case: its driver on the node, its oracle on the driver's console text."""
    profiler_ctx.lab_cache = lab_cache
    run_case(profiler_ctx)


@pytest.mark.parametrize("case", case_params(CASES, torch=True))
def test_profiler_coverage_torch(case, risky_gate, require_torch, torch_python: str, profiler_ctx, lab_cache) -> None:
    """One feature-coverage case with a PyTorch workload (provisioned PyTorch environment)."""
    profiler_ctx.torch_python = torch_python
    profiler_ctx.lab_cache = lab_cache
    run_case(profiler_ctx)

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_overhead.py -- What profiling costs real workloads: rocprofv3, torch.profiler, rocprof-sys and rocprof-compute
on PyTorch, vLLM and HPC workloads, measured baseline against profiled.

Validates:
    1. Each rocprofv3 mode's cost on tiny-kernel launches, HIP graph replay and copies is measured, and the SDK
       loaded but not collecting costs at most 1% (rpo_01, rpo_02, rpo_03, rpo_30).
    2. A GPU-bound GEMM and a decoder training step stay within the tier limits: SDK loaded but not collecting 1%,
       kernel trace 5%, HIP runtime and system trace 15% (rpo_04, rpo_05); counters and PC sampling are measured
       (rpo_06).
    3. Kernel trace cost with host-memory queue buffers, on the forced queue-replacement path and with HIP debug
       logging in every run is measured (rpo_07, rpo_08, rpo_09).
    4. torch.profiler against rocprofv3 on one training step (rpo_31); torch.compile training (rpo_32) and DDP on
       every GPU (rpo_47) under kernel and system trace, judged against the per-event cost measured in the same session
       (launch-bound steps); rocprof-sys trace cost per launch from 1, 4 and 16 threads (rpo_33).
    5. HPC mini-apps, solvers and MPI FFT under kernel trace: step time, results, records, durations, concurrency
       (rpo_66, rpo_67, rpo_69); Hugging Face BERT and TinyLlama fine-tunes (rpo_68).
    6. Distributed training: torch.profiler on every DDP rank, recovery after its window (rpo_48); ResNet-50 DDP with
       fork and forkserver loader workers (rpo_76); 7B FSDP2, MoE expert parallelism and long-context context
       parallelism with ROCTx and torch.profiler windows (rpo_77, rpo_83, rpo_84).
    7. vLLM prefill and serving on each queue path (rpo_53, rpo_54), one replica per GPU (rpo_75) and 70B TP8 serving
       (rpo_79); one rocprofv3 job per GPU writing to local, memory and shared filesystems (rpo_74).
    8. HPC applications on every GPU: rocHPCG, rocHPL, LAMMPS, WarpX, OpenMP offload with OMPT, rocprof-sys and TAU,
       Laghos with Caliper on an APU with unified memory and on a discrete GPU (rpo_87, rpo_88, rpo_90, rpo_91, rpo_92,
       rpo_96).

Measurement rules: in every case the baseline and the profiled runs differ only in the profiler prefix (or the
in-process profiler measured) and each process run is one sample. The application cases use the area's rounds
(tests/e2e/profiler/_rounds.py): a discarded unprofiled warm-up job (not in 75, 79 and 88, whose sessions start a
server or a long solve each time), then at least 3 rounds of every mode in a seeded random order per round, more rounds
(up to a cap) while an interval straddles its limit; a job's value is the median of its timed steps; the verdict is the
Student-t interval on the paired per-round ratios (95%; a case judged after every round uses 1 - 0.05 / looks per look):
PASS when the upper end is within the limit, FAIL when the lower end is above it, else INCONCLUSIVE (skipped with the
numbers). Trace records are counted inside the timed steps (the drivers' CLOCK_BOOTTIME stamps); start-up and
finalization are reported separately; a profiled run without trace records, or with fewer than the same work's other
traced runs, is not judged on time and fails. Windows: 15% inside a torch.profiler window, 1% before and after, recovery
within 3 steps, start/stop stall at most one step. Launch-bound steps of a few milliseconds are judged against the
profiler's cost per kernel dispatch and per traced API call measured on the node in the same session (the area's
_reference_cost): FAIL only when the added time's interval lies above twice that reference, the tier limit is reported.
The mode cases (rpo_01-rpo_09, rpo_30) use run_overhead.py's own method instead: a fixed number of runs per mode in
a shuffled order and a bootstrap over the runs (not paired by round, no extra runs), deciding only with 5 usable runs
per side (fewer: INCONCLUSIVE with the reason; with 3 that interval covers only about 90% at the limit). Exit status
(every case): a profiled run that exits non-zero, also after printing its result, is ``run_failed`` and one stopped at
its time limit ``hung``; a failed unprofiled run is INFRA_ERROR (the profiler is not judged). Numbers are reported as
metrics and attached as JSON.


Programs compiled via CMake from:
    tests/e2e/profiler/src/ (src/CMakeLists.txt, built once per session for --gpu-arch): api_overhead_bench,
    opt_app, hpc_miniapps, hpc_solvers, and hpc_fft_mpi and omp_walkers where MPI, rocFFT and the ROCm C compiler
    are installed. The PyTorch and vLLM workloads and the measurement drivers are staged from
    tests/e2e/profiler/overhead/drivers/. External applications (HPL, HPCG, LAMMPS, WarpX, Laghos with Caliper,
    vLLM, Hugging Face models) are used only when installed or named by their ROCM_TEST_PROFILER_* variables; the
    tests write the application inputs themselves (_inputs.py).

Program output location:
    output/test-binaries/profiler/build/<program>

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/profiler/:
    hw.gpu, layer.debug_stack, ci.weekly, e2e.stack, os.linux

Explicit markers (per case, in the parameter list):
    runtime.medium / soak, ci.nightly (unprivileged single-GPU cases of a few minutes), hw.multi_gpu + gpu_count
    (cases on every GPU of the node)
"""

from __future__ import annotations

import pytest

from tests.e2e.profiler._constants import ProfilerCase
from tests.e2e.profiler._runner import run_case
from tests.e2e.profiler._subarea import case_params
from tests.e2e.profiler.overhead._cases import CASES


@pytest.mark.parametrize("case", case_params(CASES, torch=False))
def test_profiler_overhead(case: ProfilerCase, risky_gate, profiler_ctx) -> None:
    """One overhead case with the area's test programs or a host application."""
    run_case(profiler_ctx)


@pytest.mark.parametrize("case", case_params(CASES, torch=True))
def test_profiler_overhead_torch(
    case: ProfilerCase, risky_gate, require_torch, torch_python: str, profiler_ctx
) -> None:
    """One overhead case with a PyTorch workload (provisioned PyTorch environment)."""
    profiler_ctx.torch_python = torch_python
    run_case(profiler_ctx)

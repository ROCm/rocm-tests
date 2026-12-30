# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_pytorch_profiling.py -- Profiling PyTorch, Triton and vLLM on ROCm: torch.profiler (Kineto), rocprofv3 on
framework processes, DDP and collectives, framework images.

Validates:
    1. torch.profiler's step cost with CPU activity, CPU and GPU activity over every step (within the whole-run limit
       of 5%), record_shapes, a schedule window (active steps within 15%, recovery and start/stop stall) and a
       launch-heavy workload; its trace export (rpo_179-rpo_185). Gated costs are judged on the Student-t interval of
       the paired per-round ratios over a fixed 5 rounds: an interval that straddles its limit is INCONCLUSIVE.
    2. ROCPROFILER_REGISTER_ENABLED=0 disables the SDK: torch.profiler then records no GPU events (rpo_184).
    3. torch.profiler attributes every kernel to its record_function range, records every copy, and records GPU
       activity again after collection is switched off and on (rpo_186-rpo_188).
    4. First-use latency of common ops with the SDK loaded and disabled is reported (rpo_189).
    5. torch.profiler inside rocprofv3 records GPU events (rpo_190).
    6. Python forkserver workers under rocprofv3 exit 0 (control: the same command without rocprofv3); torch.profiler
       in a spawned child records GPU events (rpo_191, rpo_192).
    7. torch.profiler keeps every kernel of CUDA-graph replays (rpo_193).
    8. A training run under system, HIP runtime or kernel trace has no GPU fault, crash or wrong loss (rpo_194).
    9. --pmc with one counter group on every rank of a DDP job gives exact losses (rpo_195).
    10. The ROCm libraries a PyTorch process loads are reported (rpo_196).
    11. PyTorch's CU carve-out keeps its effect under kernel, system and HIP runtime trace (rpo_197).
    12. rocprofv3 --attach records the kernels of an attach-ready PyTorch process (rpo_198).
    13. All-reduce bus bandwidth with one process per GPU stays within 5% at the larger half of the message sizes per
        profiler mode, with trace rows in every profiled run; every job under collection periods or selected regions
        exits (rpo_200, rpo_201).
    14. vLLM: 20 engine profiler windows complete; the engine trace has GPU kernels under rocprofv3; the server
        exits 0 under --hip-compiler-trace (rpo_202-rpo_204).
    15. HIP programs (no PyTorch) keep their guarantees under 10 profiler modes and live attach sessions: cross-stream
        kernels, host functions, CU masks, blocking sync, fork, signals, exit (rpo_350); and when a profiler attaches
        and detaches at chosen moments of a running program (rpo_362).
    16. torch.profiler, Kineto, Triton Proton and rocprofv3 features on PyTorch workloads give complete, consistent
        records (rpo_360); PyTorch keeps its behaviour under the profiler (data-loader workers, autotuning, graphs,
        GPU faults, signals; rpo_361); torch.profiler started and stopped at chosen moments (rpo_363).
    17. Profiler-relevant settings of the framework environment are judged or reported (rpo_367).

Every case checks its workload without any profiler first where it has one (a failure there is INFRA_ERROR), then
judges each profiled run against that reference. Known product defects become xfail with a plain-English
description; any other failure fails the test. Measurements are reported (report metrics), not judged.

Programs compiled via CMake from:
    tests/e2e/profiler/src/ (src/CMakeLists.txt, built once per session for --gpu-arch): attach_probe, feat_app,
    interaction_probe and interaction_module.hsaco. The PyTorch, Triton and vLLM workloads and their drivers are
    staged from tests/e2e/profiler/pytorch/drivers/ and run with the provisioned PyTorch interpreter.

Program output location:
    output/test-binaries/profiler/build/<program>

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/profiler/:
    hw.gpu, layer.debug_stack, ci.weekly, e2e.stack, os.linux

Explicit markers (per case, in the parameter list):
    runtime.fast / medium / soak, ci.nightly (unprivileged single-GPU cases of a few minutes), hw.multi_gpu +
    gpu_count (cases that need two GPUs or the whole node)
"""

from __future__ import annotations

import pytest

from tests.e2e.profiler._runner import run_case
from tests.e2e.profiler._subarea import case_params
from tests.e2e.profiler.pytorch._cases import CASES, TorchCase


@pytest.mark.parametrize("case", case_params(CASES, torch=True))
def test_profiler_pytorch(case: TorchCase, risky_gate, require_torch, torch_python: str, profiler_ctx) -> None:
    """One PyTorch profiling case with the provisioned PyTorch environment."""
    profiler_ctx.torch_python = torch_python
    run_case(profiler_ctx)


@pytest.mark.parametrize("case", case_params(CASES, torch=False))
def test_profiler_pytorch_programs(case: TorchCase, risky_gate, profiler_ctx) -> None:
    """One case of this sub-area that profiles the area's C++/HIP test programs (no PyTorch)."""
    run_case(profiler_ctx)

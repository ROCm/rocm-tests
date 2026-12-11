# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One rocprofv3 feature combination or profiling recipe (the case's ``combo``), run and checked on the node.

The node-side runner ``drivers/feature_combo_run.py`` runs the workload without the profiler (control) and under
rocprofv3 with the combination's options, reads every requested output format, checks every option's output against
the workload's known counts and prints one result line; this module builds the runner's spec (programs, hardware
profile, acquired GPUs, optional tools) and reads that line. Optional tools on the node, named by controller variables:
ROCM_TEST_PROFILER_LAMMPS (a Kokkos HIP build of LAMMPS, MX11), ROCM_TEST_PROFILER_MPIRUN (else mpirun on PATH, MX8),
ROCM_TEST_PROFILER_ROCSHMEM_MPIRUN (else mpirun on PATH, MX12: the Open MPI the rocSHMEM demo was built with, with the
shared-memory BTL vader, which Open MPI 5 does not have), ROCM_TEST_PROFILER_TRACED (Perfetto traced or tracebox,
MX15), ROCM_TEST_PROFILER_TRACE_PROCESSOR (Perfetto trace_processor_shell for the Perfetto checks),
ROCM_TEST_PROFILER_SEED (GPU order of the multi-GPU workload).
MX7 (attach) runs the built attach_target and rocprofv3 as root (root or passwordless sudo; ptrace_scope 1 needs it)
with only PATH, LD_LIBRARY_PATH, ROCR_VISIBLE_DEVICES, ROCP_TOOL_ATTACH and HSA_DISABLE_COREDUMP_ON_EXCEPTION passed:
the program and the build directory are the test user's, so run it only on a test node whose user you trust.
"""

from __future__ import annotations

import json
import os

from tests.common.profiler.hw_profile import counter
from tests.common.profiler.verdict import Verdict
from tests.e2e.profiler._constants import KEEP_OUTPUTS_ENV
from tests.e2e.profiler._context import CaseContext
from tests.e2e.profiler._torch_env import torch_precondition
from tests.e2e.profiler.combinations import _result

OPTIONAL_TOOLS = {
    "lammps": "ROCM_TEST_PROFILER_LAMMPS",
    "mpirun": "ROCM_TEST_PROFILER_MPIRUN",
    "rocshmem_mpirun": "ROCM_TEST_PROFILER_ROCSHMEM_MPIRUN",
    "traced": "ROCM_TEST_PROFILER_TRACED",
    "trace_processor": "ROCM_TEST_PROFILER_TRACE_PROCESSOR",
    "seed": "ROCM_TEST_PROFILER_SEED",
}
HW_KEYS = (
    "gfx",
    "family",
    "wave_size",
    "pcs_methods",
    "pcs_busy",
    "pcs_query_error",
    "spm",
    "spm_query_error",
    "att",
    "avail_ok",
)


def acquired_gpus(facts: dict) -> list[int]:
    """Node-order GPUs the framework gave the test (its ROCR_VISIBLE_DEVICES)."""
    return [int(x) for x in str(facts.get("rocr_visible_devices", "")).split(",") if x.strip().isdigit()]


def skipped_programs(ctx: CaseContext) -> dict[str, str]:
    out = {}
    for p in (*ctx.case.binaries, *ctx.case.optional):
        if p not in ctx.binaries:
            why = ctx.program_skip_reason(p)
            if why.startswith(f"{p} not built: "):
                out[p] = why[len(f"{p} not built: ") :]
    return out


def spec(ctx: CaseContext) -> dict:
    """The runner's spec (see drivers/feature_combo_run.py)."""
    hw = ctx.hw()
    s = {
        "out": ctx.work,
        "test": ctx.case.id,
        "rocprofv3": ctx.rocprofv3,
        "rocm": ctx.node.rock_dir,
        "programs": dict(ctx.binaries),
        "skipped": skipped_programs(ctx),
        "hw": {k: hw.get(k) for k in HW_KEYS if k in hw},
        "restored_counter": counter("SQ_WAVES_RESTORED", hw),
        "gpus": acquired_gpus(ctx.facts()),
        "risky_allowed": bool(ctx.case.risky),  # the risky gate ran before the case started
        "keep_outputs": ctx.keep_outputs,
    }
    s.update({k: os.environ[v] for k, v in OPTIONAL_TOOLS.items() if os.environ.get(v)})
    if ctx.torch_python:
        s["python"] = ctx.torch_python
    return s


def run(ctx: CaseContext) -> Verdict:
    case = ctx.case
    if case.torch:
        pre = torch_precondition(ctx, ("torch",))  # the area's one PyTorch rule (_torch_env)
        if pre is not None:
            return pre
    rr = ctx.run(
        [ctx.node.python, ctx.staged_path("drivers", "feature_combo_run.py"), case.combo, json.dumps(spec(ctx))],
        cwd=ctx.work,
        timeout=case.timeout,
        env={KEEP_OUTPUTS_ENV: "1"} if ctx.keep_outputs else None,
        label=f"combo_{case.combo}",
    )
    res = _result.parse(rr.output)
    v = _result.to_verdict(case.combo, res, rc=rr.rc, timed_out=rr.timed_out, tail=rr.output)
    for line in v.evidence.get("checks", []):
        ctx.log(line)
    return v

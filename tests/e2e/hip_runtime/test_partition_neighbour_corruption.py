# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_partition_neighbour_corruption.py -- XNACK page migration on one compute partition must
not corrupt or fault the neighbouring partition.

On one Instinct GPU in CPX or DPX, Tenant A allocates managed memory 1.5x its partition's HBM
and migrates it between the CPU and the GPU while Tenant B, on the neighbouring partition,
keeps a device sentinel and a checked GEMM running. The run checks that A's data survives every
handoff, that B's sentinel and GEMM stay correct, that A's device memory is released, and that
the kernel log stays clear of KFD faults, GPU resets and queue timeouts.

Sources:
    tests/e2e/hip_runtime/src/partition_neighbour_corruption/ (see its README.md)

The steps are the project's manual ones, one case per compute mode:

    1. cmake -S . -B build -DROCM_PATH=<rocm>             (partition_neighbour_corruption_dir)
    2. cmake --build build -j                              (partition_neighbour_corruption_dir)
    3. sudo -n ./run.sh --gpu <N> --mode CPX --cycles 2    (the cpx case)
    4. sudo -n ./run.sh --gpu <N> --mode DPX --cycles 2    (the dpx case)

``run.sh`` exits 0 for PASS, 1 for FAIL and 2 for BLOCKED (the product is not judged: a busy
GPU, an unsupported mode, too little host RAM, no root). BLOCKED is reported as a skip.

Pass criteria, as printed by the project:
    - ``run.sh`` exits 0 and its ``summary.json`` says ``pass`` for the requested mode.
    - Every ``CYCLE`` line in Tenant A's log has ``cpu_mismatches=0 gpu_mismatches=0`` and the log
      ends ``PASS tenant_a cycles=2``.
    - Tenant B's log has ``PASS tenant_b`` with ``mismatches=0 gemm_mismatches=0``.

GPU choice: the project repartitions exactly one physical GPU, and refuses (BLOCKED) when any
process is using it. The test starts at ``--gpu 0`` and moves to the next GPU while a GPU is busy,
so a node where GPU 0 is taken by another job still runs. If every GPU is busy the case is skipped.

Node hold: ``run.sh`` changes the compute mode of one GPU, and that renumbers the HIP devices of
the others. ``compute_partition`` holds every GPU on the node for this module so no other test is
using the node meanwhile, and puts the original mode back if ``run.sh`` could not. It never calls
``set``, because ``run.sh`` does the switching and restores the original mode itself. ``--memory``
is not used: a memory-mode change reloads ``amdgpu`` and drops every GPU on the host.

Preconditions: root or passwordless ``sudo`` on the node (without it the cases are skipped), and
every GPU in the same compute mode when the module starts. An interrupted earlier run can leave a
GPU repartitioned; ``compute_partition`` then fails at setup until the mode is put back. The hold
waits up to ``--gpu-acquire-timeout`` (180 s by default) for every GPU on the node to be free.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/hip_runtime/:
    hw.gpu (overridden below), layer.runtime, ci.nightly (overridden below), e2e.stack, os.linux

Explicit markers:
    hw.multi_gpu + gpu_count("all")  (hold the whole node)
    ci.weekly
    runtime.medium for the CPX case (about 20 minutes) and runtime.soak for the DPX case (about
    40 minutes), both on a 192 GB GPU
"""

from __future__ import annotations

import json
import re
import shlex

import pytest

from framework.reporting.allure_reporter import attach_text

_CYCLES = 2
# run.sh reports "out of range" before this many GPUs; the cap only bounds a runaway loop.
_MAX_GPUS = 16
_BLOCKED = 2
_GPU_BUSY = "Target GPU has running processes"
_OUT_OF_RANGE = "out of range"
# run.sh bounds Tenant A at 900 s + cycles x GiB x 60 s: about 5 hours for DPX on a 192 GB GPU.
_TIMEOUT_SECS = 6 * 3600
_READ_TIMEOUT_SECS = 120

_RESULTS_RE = re.compile(r"^Results: (?P<dir>\S+)\s*$", re.MULTILINE)
_BLOCKED_RE = re.compile(r"^BLOCKED: (?P<why>.+)$", re.MULTILINE)
_CLEAN_CYCLE_RE = re.compile(r"^CYCLE \d+ cpu_mismatches=0 gpu_mismatches=0", re.MULTILINE)
_TENANT_B_PASS_RE = re.compile(r"^PASS tenant_b .*mismatches=0 gemm_mismatches=0", re.MULTILINE)

pytestmark = [
    pytest.mark.hw.multi_gpu,  # Overrides the profile's hw.gpu: the node is held, not one GPU.
    pytest.mark.gpu_count("all"),
    pytest.mark.ci.weekly,  # Overrides the profile's ci.nightly.
    # compute_partition holds the node; keep every case on one xdist worker.
    pytest.mark.xdist_group("partition_neighbour_corruption"),
]


@pytest.fixture(scope="module", autouse=True)
def _hold_node(compute_partition):
    """Hold every GPU on the node for this module. Restoring the original mode is the plugin's job."""
    return compute_partition


def _sudo_prefix(target_executor) -> str:
    """Return ``""`` when the node user is root, ``"sudo -n "`` when it has passwordless sudo, else skip.

    Probes first and skips, like the CRIU and RVS suites, so nothing is attempted without the privilege
    that repartitioning a GPU needs.
    """
    if (target_executor.run("id -u").stdout or "").strip() == "0":
        return ""
    if not target_executor.run("sudo -n true").ok:
        pytest.skip(
            "Passwordless sudo is not available for the test user; run.sh repartitions a GPU, which needs root."
        )
    return "sudo -n "


def _run_script(target_executor, sudo: str, project: str, rock_dir: str, gpu: int, mode: str):
    """Run ``[sudo -n] env ROCM_PATH=... ./run.sh --gpu <gpu> --mode <mode> --cycles 2`` in the project directory."""
    script = f"./run.sh --gpu {gpu} --mode {mode} --cycles {_CYCLES}"
    command = f"cd {shlex.quote(project)} && {sudo}env ROCM_PATH={shlex.quote(rock_dir)} {script}"
    return target_executor.run(command, timeout=_TIMEOUT_SECS)


def _run_on_first_idle_gpu(target_executor, sudo: str, project: str, rock_dir: str, mode: str):
    """Run on GPU 0, then on the next GPU for as long as ``run.sh`` says the target GPU is busy.

    Returns ``(gpu, result, text, busy_gpus)`` for the first run that was not BLOCKED by a busy GPU.
    """
    busy: list[int] = []
    for gpu in range(_MAX_GPUS):
        result = _run_script(target_executor, sudo, project, rock_dir, gpu, mode)
        text = f"{result.stdout or ''}\n{result.stderr or ''}"
        if result.exit_code == _BLOCKED and _GPU_BUSY in text:
            busy.append(gpu)
            continue
        return gpu, result, text, busy
    return _MAX_GPUS - 1, result, text, busy


def _read_results(target_executor, results_dir: str) -> tuple[str, str, str]:
    """Return ``(summary.json, tenant_a.log, tenant_b key lines)`` from a run's results directory.

    Tenant B writes one heartbeat line per GEMM iteration, which reaches hundreds of megabytes over a
    DPX run, so only its identity and verdict lines and its last few heartbeats are read.
    """
    command = (
        f"cd {shlex.quote(results_dir)} && cat summary.json && echo '<<A>>' && tail -n 200 tenant_a.log && "
        "echo '<<B>>' && grep -E '^(DEVICE_BDF|PASS|FAIL)' tenant_b.log; tail -n 5 tenant_b.log"
    )
    read = target_executor.run(command, timeout=_READ_TIMEOUT_SECS)
    text = read.stdout or ""
    summary, _, rest = text.partition("<<A>>")
    tenant_a, _, tenant_b = rest.partition("<<B>>")
    return summary.strip(), tenant_a, tenant_b


@pytest.mark.os.linux
@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("CPX", id="cpx", marks=pytest.mark.runtime.medium),  # about 20 minutes
        pytest.param("DPX", id="dpx", marks=pytest.mark.runtime.soak),  # about 40 minutes
    ],
)
def test_partition_neighbour_corruption(
    target_executor, partition_neighbour_corruption_dir: str, rock_dir: str, mode: str
):
    """Run ``run.sh --mode <mode> --cycles 2`` on one idle GPU and check the project's pass lines."""
    sudo = _sudo_prefix(target_executor)
    gpu, result, text, busy = _run_on_first_idle_gpu(
        target_executor, sudo, partition_neighbour_corruption_dir, rock_dir, mode
    )
    attach_text(text[-8000:], f"run.sh output ({mode}, gpu {gpu})")

    results = _RESULTS_RE.search(text)
    summary_text = tenant_a = tenant_b = ""
    if results:
        summary_text, tenant_a, tenant_b = _read_results(target_executor, results.group("dir"))
        attach_text(summary_text, "summary.json")
        attach_text(tenant_a, "tenant_a.log")
        attach_text(tenant_b, "tenant_b.log (key lines and last heartbeats)")

    if result.exit_code == _BLOCKED:
        why = _BLOCKED_RE.findall(text)
        reason = why[-1] if why else "run.sh reported BLOCKED"
        if busy and _OUT_OF_RANGE in text:
            reason = f"every GPU has running processes (tried GPUs {busy}); {reason}"
        pytest.skip(f"{mode}: {reason}")

    assert result.exit_code == 0, f"run.sh --mode {mode} failed (exit={result.exit_code}) on GPU {gpu}:\n{text[-3000:]}"
    assert results, f"run.sh did not print its results directory:\n{text[-1500:]}"

    assert summary_text, f"could not read summary.json from {results.group('dir')}"
    summary = json.loads(summary_text)
    assert summary["overall_result"] == "pass", f"summary.json is not a pass: {summary}"
    assert summary["mode"] == mode, f"summary.json reports mode {summary['mode']}, expected {mode}"
    assert (
        f"PASS tenant_a cycles={_CYCLES}" in tenant_a
    ), f"Tenant A did not finish {_CYCLES} cycles:\n{tenant_a[-1500:]}"
    clean_cycles = len(_CLEAN_CYCLE_RE.findall(tenant_a))
    assert clean_cycles == _CYCLES, f"expected {_CYCLES} clean CYCLE lines, found {clean_cycles}:\n{tenant_a[-1500:]}"
    assert _TENANT_B_PASS_RE.search(
        tenant_b
    ), f"Tenant B did not pass its sentinel and GEMM checks:\n{tenant_b[-1500:]}"

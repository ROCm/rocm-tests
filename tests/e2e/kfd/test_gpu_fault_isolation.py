# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A GPU memory fault in one process must not change the results of other processes on the same GPU.

The fault program launches a kernel that writes outside its buffer, as a buggy application would, and must report
the fault (``FAULTED``). The tests check well-behaved jobs while that happens:

1. ``test_gpu_fault_isolation[next_process]``: in each of 10 rounds the fault program faults and exits, then a fresh
   process fills a 64 MiB buffer with ``hipMemset`` and reads it back. Every fill must be correct.
2. ``test_gpu_fault_isolation[running_job]``: a 16 MiB fill-and-verify loop runs for 15 s while a loop of fault
   programs keeps faulting. The fill loop must report no API error and no wrong data.
3. ``test_gpu_fault_isolation_rccl``: ``ncclAllReduce`` runs on every GPU of the node six times while a loop of fault
   programs keeps faulting on the first of them. Every sum must be correct and no call may fail.

Each case first runs its well-behaved job without any fault, as a control. No process is killed while it takes a
fault: the loop of fault programs is ended between two fault programs. Afterwards fills run until one is correct, so
a later test starts on a clean GPU.

The tests are ``gpu_state.mutating``: a fault leaves state on the GPU that other work can see, which is what they
check. The framework skips them unless pytest runs with ``--gpu-state-mutations=allow``, which belongs on an
exclusively reserved host.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/kfd/:
    hw.gpu, layer.driver, ci.nightly, e2e.stack, os.linux
These tests override the cadence to ci.weekly; the rccl test overrides hw.gpu with hw.multi_gpu.
"""

from __future__ import annotations

import shlex

import pytest

_ROUNDS = 10
_BASELINE_RUNS = 3
_LOOP_SECONDS = 15
_FAULTS_DURING_LOOP = 400
_RCCL_ROUNDS = 40
_RCCL_TRIALS = 6
_RCCL_LIMIT = 90
_FAULTS_DURING_RCCL = 150
_SETTLE_RUNS = 5
_TIMEOUT = 180.0


def _run(target_executor, cmd: str, timeout: float = _TIMEOUT) -> tuple[bool, str]:
    result = target_executor.run(cmd, timeout=timeout)
    return result.ok, ((result.stdout or "") + (result.stderr or ""))[-1500:]


def _while_faulting(job: str, provoker: str, faults: int) -> str:
    """Shell command that runs ``job`` while a loop of up to ``faults`` fault programs runs in the background."""
    script = (
        f"( for i in $(seq {faults}); do {provoker}; done ) >/dev/null 2>&1 & "
        f"faulter=$!; sleep 1; {job}; rc=$?; kill $faulter 2>/dev/null; wait $faulter 2>/dev/null; exit $rc"
    )
    return f"bash -c {shlex.quote(script)}"


def _settle(target_executor, fill: str) -> None:
    for _ in range(_SETTLE_RUNS):
        if target_executor.run(fill, timeout=_TIMEOUT).ok:
            return


def _next_process(target_executor, provoker: str, fill: str, loop: str) -> list[str]:
    for run in range(1, _BASELINE_RUNS + 1):
        ok, text = _run(target_executor, fill)
        assert ok, f"control run {run}: the fill was wrong with no GPU fault:\n{text}"
    failures = []
    for round_no in range(1, _ROUNDS + 1):
        _, text = _run(target_executor, provoker)
        assert "FAULTED" in text, f"round {round_no}: the fault program did not take a GPU fault:\n{text}"
        ok, text = _run(target_executor, fill)
        if not ok:
            failures.append(f"round {round_no}: {text.strip().splitlines()[-1] if text.strip() else '(no output)'}")
    return failures


def _running_job(target_executor, provoker: str, fill: str, loop: str) -> list[str]:
    ok, text = _run(target_executor, loop)
    assert ok, f"control: the fill loop failed with no GPU fault:\n{text}"
    ok, text = _run(target_executor, _while_faulting(loop, provoker, _FAULTS_DURING_LOOP))
    return [] if ok else [text.strip()]


@pytest.mark.ci.weekly
@pytest.mark.gpu_state.mutating
@pytest.mark.runtime.fast
@pytest.mark.parametrize("scenario", [_next_process, _running_job], ids=["next_process", "running_job"])
def test_gpu_fault_isolation(
    target_executor,
    ld_path: dict,
    scenario,
    gpu_fault_provoker_binary: str,
    fill_readback_check_binary: str,
    fill_loop_check_binary: str,
):
    """hipMemset fills of another process stay correct while the fault program faults on the same GPU."""
    env = f"env LD_LIBRARY_PATH={shlex.quote(ld_path['LD_LIBRARY_PATH'])}"
    provoker = f"{env} {shlex.quote(gpu_fault_provoker_binary)}"
    fill = f"{env} {shlex.quote(fill_readback_check_binary)} 64"
    loop = f"{env} {shlex.quote(fill_loop_check_binary)} {_LOOP_SECONDS}"
    try:
        failures = scenario(target_executor, provoker, fill, loop)
    finally:
        _settle(target_executor, fill)
    assert not failures, "a hipMemset fill in another process lost data or failed after GPU faults:\n" + "\n".join(
        failures
    )


@pytest.mark.ci.weekly
@pytest.mark.gpu_state.mutating
@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count("all")
@pytest.mark.runtime.medium
def test_gpu_fault_isolation_rccl(
    target_executor,
    ld_path: dict,
    gpu_fault_provoker_binary: str,
    rccl_allreduce_check_binary: str,
    fill_readback_check_binary: str,
):
    """An AllReduce job on every GPU stays correct while the fault program faults on one of them."""
    env = f"env LD_LIBRARY_PATH={shlex.quote(ld_path['LD_LIBRARY_PATH'])}"
    job = f"{env} timeout {_RCCL_LIMIT} {shlex.quote(rccl_allreduce_check_binary)} {_RCCL_ROUNDS}"
    # HIP_VISIBLE_DEVICES picks the first reserved GPU for the fault program; the AllReduce job uses that GPU too.
    provoker = f"{env} HIP_VISIBLE_DEVICES=0 {shlex.quote(gpu_fault_provoker_binary)}"
    fill = f"{env} HIP_VISIBLE_DEVICES=0 {shlex.quote(fill_readback_check_binary)} 64"

    ok, text = _run(target_executor, job)
    assert ok, f"control: the AllReduce job failed with no GPU fault:\n{text}"
    failures = []
    try:
        for trial in range(1, _RCCL_TRIALS + 1):
            ok, text = _run(target_executor, _while_faulting(job, provoker, _FAULTS_DURING_RCCL))
            if not ok:
                summary = [line for line in text.splitlines() if line.startswith("gpus=")]
                failures.append(f"trial {trial}: {summary[-1] if summary else '(no summary: hung or crashed)'}")
    finally:
        _settle(target_executor, fill)
    assert not failures, (
        f"{len(failures)} of {_RCCL_TRIALS} AllReduce runs failed while another process faulted on one of the "
        "GPUs:\n" + "\n".join(failures)
    )

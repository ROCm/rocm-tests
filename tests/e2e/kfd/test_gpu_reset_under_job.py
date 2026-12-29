# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A job that is using a GPU when the GPU is reset must see an error and end on its own.

Each case starts a job on the first reserved GPU, resets that GPU a few seconds later
(``amd-smi reset -g <PCI bus id> --gpureset``), and checks how the job ends. The reset invalidates the job's queues;
the job may fail, but it has to return.

- ``running``: a fill-and-verify loop asked to run for 20 s.
- ``idle``: a job writes 64 MiB, is idle across the reset, then reads the data back and launches a kernel.
- ``rccl``: ``ncclAllReduce`` on every GPU across the reset.

Pass requires, for every case: the reset succeeds, the job exits on its own within 60 s (it is not ended by the time
limit and not killed by a signal), the job never reports success with wrong data, and a fresh job then fills a buffer
correctly.

The test is ``gpu_state.mutating``: the framework skips it unless pytest runs with ``--gpu-state-mutations=allow``,
which belongs on an exclusively reserved host. It reserves every GPU, because on a node whose GPUs are linked a reset
covers all of them. amd-smi runs as root, directly or through ``sudo -n``.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/kfd/:
    hw.gpu, layer.driver, ci.nightly, e2e.stack, os.linux
This test overrides the cadence to ci.weekly and hw.gpu with hw.multi_gpu.
"""

from __future__ import annotations

import shlex

import pytest

from tests.e2e.kfd._gpu_state import AmdSmi, reserved_gpu_bdf

_JOB_LIMIT = 60
_RESET_LIMIT = 180
_TIMEOUT = 300.0
# job kind -> (fixture with the binary, arguments, seconds before the reset)
_JOBS = {
    "running": ("fill_loop_check_binary", "20", 4),
    "idle": ("reset_idle_holder_binary", "14", 5),
    "rccl": ("rccl_allreduce_check_binary", "4000", 6),
}


@pytest.mark.ci.weekly
@pytest.mark.gpu_state.mutating
@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count("all")
@pytest.mark.runtime.fast
@pytest.mark.parametrize("job_kind", list(_JOBS))
def test_gpu_reset_under_job(
    request,
    target_executor,
    rock_dir: str,
    ld_path: dict,
    job_kind: str,
    gpu_fault_provoker_binary: str,
    fill_readback_check_binary: str,
):
    """Reset the GPU under a job and require the job to end on its own."""
    smi = AmdSmi(target_executor, rock_dir, ld_path)
    bdf = reserved_gpu_bdf(target_executor, ld_path, gpu_fault_provoker_binary)
    fixture, args, delay = _JOBS[job_kind]
    binary = request.getfixturevalue(fixture)
    job = f"{smi.env} timeout {_JOB_LIMIT} {shlex.quote(binary)} {args}"
    reset = smi.as_root(f"reset -g {bdf} --gpureset", kill_after=_RESET_LIMIT)
    script = f'{job} & job=$!; sleep {delay}; {reset}; echo "reset_rc=$?"; wait $job; echo "job_rc=$?"'
    result = target_executor.run(f"bash -c {shlex.quote(script)}", timeout=_TIMEOUT)
    text = ((result.stdout or "") + "\n" + (result.stderr or ""))[-2000:]
    assert "reset_rc=0" in text, f"{job_kind}: the GPU reset did not succeed:\n{text}"
    codes = [line.split("=", 1)[1] for line in text.splitlines() if line.startswith("job_rc=")]
    assert codes, f"{job_kind}: the job's exit status was not captured:\n{text}"
    code = int(codes[-1])

    assert "SILENT_DATA_LOSS" not in text, f"{job_kind}: after the reset the job read wrong data as a success:\n{text}"
    assert code != 124, f"{job_kind}: the job was still running {_JOB_LIMIT} s after it started:\n{text}"
    assert code < 128, f"{job_kind}: the job was killed by signal {code - 128} instead of returning an error:\n{text}"

    fill = f"{smi.env} {shlex.quote(fill_readback_check_binary)} 64"
    after = target_executor.run(fill, timeout=_TIMEOUT)
    assert after.ok, f"{job_kind}: a fresh job failed after the GPU reset:\n{(after.stdout or '')[-800:]}"

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""GPU process isolation on the reserved GPU: faults must still be reported, and jobs must share the GPU.

Both tests enable process isolation on the GPU the framework reserves (``amd-smi set -g <PCI bus id> -R 1``), check
that amd-smi reads it back as enabled, and restore the GPU's original setting at the end.

1. ``test_process_isolation_gpu_fault_is_reported``: the fault program launches a kernel that writes outside its
   buffer. The runtime must report the fault to that program: ``hipDeviceSynchronize`` returns an error and the
   program prints ``FAULTED``. The test takes one fault with process isolation disabled as a control, then 20 with it
   enabled, each from a new process, because a driver can report some faults and lose a later one. Every fault must
   be reported within 60 s. No process is killed.
2. ``test_process_isolation_tenant_progress``: two fill-and-verify loops share the GPU for 12 s, with process isolation
   disabled as a control and then enabled. Neither loop may report an API error or wrong data, and the slower loop
   must complete at least a tenth of the iterations of the faster one.

The tests are ``gpu_state.mutating``: the framework skips them unless pytest runs with ``--gpu-state-mutations=allow``,
which belongs on an exclusively reserved host. amd-smi runs as root, directly or through ``sudo -n``. The tests skip on
a GPU where amd-smi reports process isolation as not supported.

A driver that fails the fault test can be left deadlocked: GPU processes on every GPU of the node then block in the
kernel, and the node needs a reboot or power cycle. Run it only where the node can be recovered.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/kfd/:
    hw.gpu, layer.driver, ci.nightly, e2e.stack, os.linux
These tests override the cadence to ci.weekly.
"""

from __future__ import annotations

import contextlib
import re
import shlex

import pytest

from tests.e2e.kfd._gpu_state import AmdSmi, reserved_gpu_bdf

_FAULT_WAIT_SECONDS = 60
_ISOLATED_FAULTS = 20
_SHARE_SECONDS = 12
_MIN_SHARE = 0.1
_LOOP_SUMMARY = re.compile(r"iterations=(\d+) api_errors=(\d+) wrong_data=(\d+)")
_TIMEOUT = 180.0


def _isolation_state(smi: AmdSmi, bdf: str) -> str:
    """Return the GPU's process isolation state as amd-smi reports it: ``Enabled`` or ``Disabled``."""
    result = smi.run(f"static -g {bdf} -R")
    output = (result.stdout or "") + (result.stderr or "")
    match = re.search(r"PROCESS_ISOLATION:\s+(\S+)", output)
    if "AMDSMI_STATUS_NOT_SUPPORTED" in output or (match and match.group(1) == "N/A"):
        pytest.skip(f"amd-smi reports process isolation as not supported on {bdf}")
    assert result.ok, f"amd-smi static -g {bdf} -R failed (exit={result.exit_code}):\n{output[-1500:]}"
    assert match, f"amd-smi static -g {bdf} -R printed no PROCESS_ISOLATION state:\n{output[-1500:]}"
    assert match.group(1) in ("Enabled", "Disabled"), f"unexpected process isolation state on {bdf}: {match.group(1)}"
    return match.group(1)


def _set_isolation(smi: AmdSmi, bdf: str, flag: int) -> None:
    """Enable (1) or disable (0) process isolation on the GPU."""
    result = smi.executor.run(smi.as_root(f"set -g {bdf} -R {flag}"), timeout=60.0)
    output = (result.stdout or "") + (result.stderr or "")
    if "AMDSMI_STATUS_NOT_SUPPORTED" in output:
        pytest.skip(f"amd-smi reports process isolation as not supported on {bdf}")
    assert result.ok, f"amd-smi set -g {bdf} -R {flag} failed (exit={result.exit_code}):\n{output[-1500:]}"


@contextlib.contextmanager
def _isolation_restored(smi: AmdSmi, bdf: str):
    """Start with process isolation disabled on the GPU and put back its original setting at the end."""
    original = _isolation_state(smi, bdf)
    try:
        if original != "Disabled":
            _set_isolation(smi, bdf, 0)
        yield
    finally:
        # After a fault that did not return the driver is stuck, so this restore is best effort.
        restore = smi.executor.run(smi.as_root(f"set -g {bdf} -R {1 if original == 'Enabled' else 0}"), timeout=60.0)
    assert restore.ok, f"could not restore process isolation to {original} on {bdf}:\n{restore.stdout}{restore.stderr}"


def _enable_isolation(smi: AmdSmi, bdf: str) -> None:
    _set_isolation(smi, bdf, 1)
    assert _isolation_state(smi, bdf) == "Enabled", f"process isolation did not enable on {bdf}"


def _fault(target_executor, env: str, provoker: str) -> str:
    """Take one GPU fault in a new process and return what the fault program printed.

    The program runs detached and its output is polled, so that a program stuck in the driver cannot block the test.
    """
    script = (
        f'out=$(mktemp); {env} setsid {provoker} > "$out" 2>&1 < /dev/null & '
        f"for i in $(seq {_FAULT_WAIT_SECONDS}); do grep -q 'sync ->' \"$out\" && break; sleep 1; done; "
        'cat "$out"; rm -f "$out"'
    )
    return target_executor.run(f"bash -c {shlex.quote(script)}", timeout=_TIMEOUT).stdout or ""


def _two_jobs(target_executor, env: str, loop: str, label: str) -> tuple[int, int]:
    """Run two fill-and-verify loops at once on the reserved GPU; return their iteration counts, smaller first."""
    job = f"{env} timeout 90 {loop} {_SHARE_SECONDS}"
    result = target_executor.run(f"bash -c {shlex.quote(f'{job} & {job} & wait')}", timeout=_TIMEOUT)
    runs = _LOOP_SUMMARY.findall(result.stdout or "")
    assert len(runs) == 2, f"{label}: expected two job summaries:\n{(result.stdout or '')[-1000:]}"
    for iterations, api_errors, wrong in runs:
        assert api_errors == "0", f"{label}: a job reported API errors: iterations={iterations} api_errors={api_errors}"
        assert wrong == "0", f"{label}: a job read back wrong data: iterations={iterations} wrong_data={wrong}"
    counts = sorted(int(run[0]) for run in runs)
    return counts[0], counts[1]


@pytest.mark.ci.weekly
@pytest.mark.gpu_state.mutating
@pytest.mark.runtime.fast
def test_process_isolation_gpu_fault_is_reported(
    target_executor,
    rock_dir: str,
    ld_path: dict,
    gpu_fault_provoker_binary: str,
):
    """One GPU fault with process isolation disabled, then 20 with it enabled, on the reserved GPU."""
    smi = AmdSmi(target_executor, rock_dir, ld_path)
    bdf = reserved_gpu_bdf(target_executor, ld_path, gpu_fault_provoker_binary)
    provoker = shlex.quote(gpu_fault_provoker_binary)
    with _isolation_restored(smi, bdf):
        text = _fault(target_executor, smi.env, provoker)
        assert "FAULTED" in text, f"process isolation disabled: the GPU fault was not reported:\n{text[-1000:]}"
        _enable_isolation(smi, bdf)
        for attempt in range(1, _ISOLATED_FAULTS + 1):
            text = _fault(target_executor, smi.env, provoker)
            assert "FAULTED" in text, (
                f"process isolation enabled: GPU fault {attempt} of {_ISOLATED_FAULTS} was not reported within "
                f"{_FAULT_WAIT_SECONDS} s; the driver is probably deadlocked and the node needs a reboot.\n"
                f"fault program output:\n{text[-1000:]}"
            )


@pytest.mark.ci.weekly
@pytest.mark.gpu_state.mutating
@pytest.mark.runtime.fast
def test_process_isolation_tenant_progress(
    target_executor,
    rock_dir: str,
    ld_path: dict,
    gpu_fault_provoker_binary: str,
    fill_loop_check_binary: str,
):
    """Two jobs share the reserved GPU, with process isolation disabled and then enabled."""
    smi = AmdSmi(target_executor, rock_dir, ld_path)
    bdf = reserved_gpu_bdf(target_executor, ld_path, gpu_fault_provoker_binary)
    loop = shlex.quote(fill_loop_check_binary)
    with _isolation_restored(smi, bdf):
        slow, fast = _two_jobs(target_executor, smi.env, loop, "process isolation disabled")
        assert (
            slow >= _MIN_SHARE * fast
        ), f"process isolation disabled: the two jobs did not share the GPU: {slow} and {fast} iterations"
        _enable_isolation(smi, bdf)
        slow, fast = _two_jobs(target_executor, smi.env, loop, "process isolation enabled")
        assert slow >= _MIN_SHARE * fast, (
            f"process isolation enabled: one job was starved: {slow} iterations against {fast} for the other "
            f"in {_SHARE_SECONDS} s"
        )

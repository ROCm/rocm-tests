# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""With GPU process isolation enabled, a GPU memory access fault must still be reported.

The fault program launches a kernel that writes outside its buffer. The runtime must report the fault to
that program: ``hipDeviceSynchronize`` returns an error and the program prints ``FAULTED``. The test takes
one fault with process isolation disabled as a control, then enables process isolation on the same GPU
(``amd-smi set -g <PCI bus id> -R 1``) and takes 20 more faults, each from a new process, because a driver can
report some faults and lose a later one. Every fault must be reported within 60 s. No process is killed. The
GPU's original process isolation setting is restored at the end.

The test is ``gpu_state.mutating``: the framework skips it unless pytest runs with
``--gpu-state-mutations=allow``, which belongs on an exclusively reserved host. amd-smi runs as root,
directly or through ``sudo -n``. The test skips on a GPU where amd-smi reports process isolation as not
supported.

A driver that fails this test can be left deadlocked: GPU processes on every GPU of the node then block in
the kernel, and the node needs a reboot or power cycle. Run it only where the node can be recovered.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/kfd/:
    hw.gpu, layer.driver, ci.nightly, e2e.stack, os.linux
This test overrides the cadence to ci.weekly.
"""

from __future__ import annotations

import re
import shlex

import pytest

_FAULT_WAIT_SECONDS = 60
_ISOLATED_FAULTS = 20
_TIMEOUT = 180.0


def _isolation_state(target_executor, smi: str, bdf: str) -> str:
    """Return the GPU's process isolation state as amd-smi reports it: ``Enabled`` or ``Disabled``."""
    result = target_executor.run(f"{smi} static -g {bdf} -R", timeout=_TIMEOUT)
    output = (result.stdout or "") + (result.stderr or "")
    match = re.search(r"PROCESS_ISOLATION:\s+(\S+)", output)
    if "AMDSMI_STATUS_NOT_SUPPORTED" in output or (match and match.group(1) == "N/A"):
        pytest.skip(f"amd-smi reports process isolation as not supported on {bdf}")
    assert result.ok, f"amd-smi static -g {bdf} -R failed (exit={result.exit_code}):\n{output[-1500:]}"
    assert match, f"amd-smi static -g {bdf} -R printed no PROCESS_ISOLATION state:\n{output[-1500:]}"
    assert match.group(1) in ("Enabled", "Disabled"), f"unexpected process isolation state on {bdf}: {match.group(1)}"
    return match.group(1)


def _set_isolation(target_executor, root_smi: str, bdf: str, flag: int) -> None:
    """Enable (1) or disable (0) process isolation on the GPU."""
    result = target_executor.run(f"timeout -s KILL 30 {root_smi} set -g {bdf} -R {flag}", timeout=60.0)
    output = (result.stdout or "") + (result.stderr or "")
    if "AMDSMI_STATUS_NOT_SUPPORTED" in output:
        pytest.skip(f"amd-smi reports process isolation as not supported on {bdf}")
    assert result.ok, f"amd-smi set -g {bdf} -R {flag} failed (exit={result.exit_code}):\n{output[-1500:]}"


def _fault(target_executor, env: str, provoker: str) -> str:
    """Take one GPU fault in a new process and return what the fault program printed.

    The program runs detached and its output is polled, so that a program stuck in the driver cannot block
    the test.
    """
    script = (
        f'out=$(mktemp); {env} setsid {provoker} > "$out" 2>&1 < /dev/null & '
        f"for i in $(seq {_FAULT_WAIT_SECONDS}); do grep -q 'sync ->' \"$out\" && break; sleep 1; done; "
        'cat "$out"; rm -f "$out"'
    )
    return target_executor.run(f"bash -c {shlex.quote(script)}", timeout=_TIMEOUT).stdout or ""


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
    env = f"env LD_LIBRARY_PATH={shlex.quote(ld_path['LD_LIBRARY_PATH'])}"
    amd_smi = f"{rock_dir.rstrip('/')}/bin/amd-smi"
    if not target_executor.run(f"test -x {shlex.quote(amd_smi)}", timeout=30.0).ok:
        pytest.fail(f"amd-smi not found at {amd_smi}")
    smi = f"{env} {shlex.quote(amd_smi)}"
    root_smi = smi
    if (target_executor.run("id -u", timeout=30.0).stdout or "").strip() != "0":
        if not target_executor.run("sudo -n true", timeout=30.0).ok:
            pytest.fail("amd-smi needs root or passwordless sudo: sudo -n true failed")
        root_smi = f"sudo -n {smi}"
    provoker = shlex.quote(gpu_fault_provoker_binary)

    # amd-smi and HIP number GPUs differently, so amd-smi gets the PCI bus id HIP reports for the reserved GPU.
    listing = target_executor.run(f"{env} {provoker} --bdf-only", timeout=60.0)
    assert listing.ok, f"the fault program could not open the reserved GPU:\n{listing.stdout}{listing.stderr}"
    match = re.search(r"^DEVICE (\S+)$", listing.stdout or "", re.MULTILINE)
    assert match, f"the fault program printed no PCI bus id:\n{listing.stdout}"
    bdf = match.group(1)

    original = _isolation_state(target_executor, smi, bdf)
    try:
        if original != "Disabled":
            _set_isolation(target_executor, root_smi, bdf, 0)
        text = _fault(target_executor, env, provoker)
        assert "FAULTED" in text, f"process isolation disabled: the GPU fault was not reported:\n{text[-1000:]}"

        _set_isolation(target_executor, root_smi, bdf, 1)
        assert _isolation_state(target_executor, smi, bdf) == "Enabled", f"process isolation did not enable on {bdf}"
        for attempt in range(1, _ISOLATED_FAULTS + 1):
            text = _fault(target_executor, env, provoker)
            assert "FAULTED" in text, (
                f"process isolation enabled: GPU fault {attempt} of {_ISOLATED_FAULTS} was not reported within "
                f"{_FAULT_WAIT_SECONDS} s; the driver is probably deadlocked and the node needs a reboot.\n"
                f"fault program output:\n{text[-1000:]}"
            )
    finally:
        # After a fault that did not return the driver is stuck, so this restore is best effort.
        restore = target_executor.run(
            f"timeout -s KILL 30 {root_smi} set -g {bdf} -R {1 if original == 'Enabled' else 0}", timeout=60.0
        )
    assert restore.ok, f"could not restore process isolation to {original} on {bdf}:\n{restore.stdout}{restore.stderr}"

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Killing a process while it takes a GPU memory fault must not hang the driver.

``fault_exit_race`` keeps eight processes at a time taking a GPU memory access fault (a kernel writes outside its
buffer) and kills each with SIGKILL 0 to 30 ms after it starts faulting, for 120 s. After every batch a fresh process
initialises HIP and exits. Every killed process must be reaped, and every fresh process must exit, within 20 s.

The test is ``gpu_state.mutating``: the framework skips it unless pytest runs with ``--gpu-state-mutations=allow``,
which belongs on an exclusively reserved host. A driver that fails it is left hung: every GPU process then blocks in
the kernel at exit, and the node needs a reboot or power cycle. Run it only where the node can be recovered.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/kfd/:
    hw.gpu, layer.driver, ci.nightly, e2e.stack, os.linux
This test overrides the cadence to ci.weekly.
"""

from __future__ import annotations

import shlex

import pytest

_SECONDS = 120
_PROCS = 8
_MAX_KILL_DELAY_US = 30000
_REAP_SECONDS = 20
_TIMEOUT = 300.0


@pytest.mark.ci.weekly
@pytest.mark.gpu_state.mutating
@pytest.mark.runtime.fast
def test_gpu_fault_kill_race(target_executor, ld_path: dict, fault_exit_race_binary: str):
    """Kill processes while they take a GPU fault; the driver must reap them and keep working."""
    cmd = shlex.join(
        [
            "env",
            f"LD_LIBRARY_PATH={ld_path['LD_LIBRARY_PATH']}",
            fault_exit_race_binary,
            str(_SECONDS),
            str(_PROCS),
            str(_MAX_KILL_DELAY_US),
            str(_REAP_SECONDS),
        ]
    )
    result = target_executor.run(cmd, timeout=_TIMEOUT)
    text = ((result.stdout or "") + (result.stderr or ""))[-2000:]
    assert result.exit_code != 3, (
        "the driver hung: a process killed during a GPU fault, or a fresh GPU process, did not exit; "
        f"the node needs a reboot.\n{text}"
    )
    assert result.ok, f"fault_exit_race did not complete (exit={result.exit_code}):\n{text}"
    assert "NO_HANG" in (result.stdout or ""), f"fault_exit_race printed no result:\n{text}"

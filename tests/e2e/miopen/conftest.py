# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fixtures for the MIOpen driver test area."""

import shlex

import pytest

# Per MIOpenDriver command.
_RUN_TIMEOUT = 300.0


@pytest.fixture(autouse=True)
def require_miopen_driver(rock_dir: str, target_executor) -> None:
    """Fail early if MIOpenDriver binary is absent or not executable.

    Function-scoped (not session) because target_executor is function-scoped;
    a session fixture cannot consume a function-scoped fixture.

    The check runs through target_executor so it works for both local and
    remote (SSH) executors — the binary lives on the execution node, which is
    not the controller host in remote-node mode.
    """
    driver = f"{rock_dir}/bin/MIOpenDriver"
    result = target_executor.run(f"test -x {driver}")
    if not result.ok:
        pytest.fail(
            f"MIOpenDriver not found or not executable at {driver}. "
            "Ensure MIOpen is installed and rock_dir points to the correct ROCm path."
        )


@pytest.fixture
def miopen_gpu_id(target_executor, rock_dir: str) -> str:
    """Last line of rocm_agent_enumerator, e.g. gfx942; empty if it prints nothing."""
    result = target_executor.run(shlex.quote(f"{rock_dir}/bin/rocm_agent_enumerator"))
    lines = (result.stdout or "").strip().splitlines()
    return lines[-1].strip() if lines else ""


@pytest.fixture
def miopen_driver_run(target_executor, rock_dir: str, ld_path: dict):
    """Return run(args) -> (exit code, combined stdout+stderr) of one MIOpenDriver command."""
    driver = shlex.quote(f"{rock_dir}/bin/MIOpenDriver")
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])

    def run(args: str) -> tuple[int, str]:
        result = target_executor.run(f"env LD_LIBRARY_PATH={ld} {driver} {args} 2>&1", timeout=_RUN_TIMEOUT)
        return result.exit_code, (result.stdout or "") + (result.stderr or "")

    return run

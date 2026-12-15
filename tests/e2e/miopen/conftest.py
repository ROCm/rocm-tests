# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fixtures for the MIOpen driver test area."""

import os

import pytest


@pytest.fixture(autouse=True)
def require_miopen_driver(rock_dir: str, target_executor) -> None:
    """Fail early if MIOpenDriver binary is absent or not executable.

    Function-scoped (not session) because target_executor is function-scoped;
    a session fixture cannot consume a function-scoped fixture.

    The check runs through target_executor so it works for both local and
    remote (SSH) executors — the binary lives on the execution node, which is
    not the controller host in remote-node mode.
    """
    if os.name == "nt":
        driver = os.path.join(rock_dir, "bin", "MIOpenDriver.exe")
        result = target_executor.run(f'if exist "{driver}" (exit /b 0) else (exit /b 1)')
    else:
        driver = f"{rock_dir}/bin/MIOpenDriver"
        result = target_executor.run(f"test -x {driver}")
    if not result.ok:
        pytest.fail(
            f"MIOpenDriver not found or not executable at {driver}. "
            "Ensure MIOpen is installed and rock_dir points to the correct ROCm path."
        )

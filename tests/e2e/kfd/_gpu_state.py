# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""amd-smi as root and the reserved GPU's PCI bus id, for the kfd tests that change GPU state."""

from __future__ import annotations

import re
import shlex

import pytest


class AmdSmi:
    """``<rock_dir>/bin/amd-smi``; as root it runs directly for the root user, otherwise through ``sudo -n``."""

    def __init__(self, target_executor, rock_dir: str, ld_path: dict):
        self.executor = target_executor
        self.env = f"env LD_LIBRARY_PATH={shlex.quote(ld_path['LD_LIBRARY_PATH'])}"
        path = f"{rock_dir.rstrip('/')}/bin/amd-smi"
        if not target_executor.run(f"test -x {shlex.quote(path)}", timeout=30.0).ok:
            pytest.fail(f"amd-smi not found at {path}")
        self.cmd = f"{self.env} {shlex.quote(path)}"
        self.root_cmd = self.cmd
        if (target_executor.run("id -u", timeout=30.0).stdout or "").strip() != "0":
            if not target_executor.run("sudo -n true", timeout=30.0).ok:
                pytest.fail("amd-smi needs root or passwordless sudo: sudo -n true failed")
            self.root_cmd = f"sudo -n {self.cmd}"

    def run(self, args: str, timeout: float = 180.0):
        """Run ``amd-smi <args>`` as the test user."""
        return self.executor.run(f"{self.cmd} {args}", timeout=timeout)

    def as_root(self, args: str, kill_after: int = 30) -> str:
        """Command line for ``amd-smi <args>`` as root; answers ``y`` to a prompt, killed after kill_after s."""
        return f"printf 'y\\n' | timeout -s KILL {kill_after} {self.root_cmd} {args}"


def reserved_gpu_bdf(target_executor, ld_path: dict, provoker: str) -> str:
    """PCI bus id of HIP device 0, the reserved GPU, as amd-smi takes it in ``-g``.

    amd-smi and HIP number GPUs differently. ``gpu_fault_provoker --bdf-only`` prints the bus id and takes no fault.
    """
    env = f"env LD_LIBRARY_PATH={shlex.quote(ld_path['LD_LIBRARY_PATH'])}"
    listing = target_executor.run(f"{env} {shlex.quote(provoker)} --bdf-only", timeout=60.0)
    assert listing.ok, f"the fault program could not open the reserved GPU:\n{listing.stdout}{listing.stderr}"
    match = re.search(r"^DEVICE (\S+)$", listing.stdout or "", re.MULTILINE)
    assert match, f"the fault program printed no PCI bus id:\n{listing.stdout}"
    return match.group(1)

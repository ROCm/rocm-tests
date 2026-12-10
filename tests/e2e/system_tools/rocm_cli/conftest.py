# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Environment fixtures for tests/e2e/system_tools/rocm_cli/."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging

import pytest

from framework.rocm.libs import amd_smi
from tests.common.rocm_cli_installer import ensure_rocm_cli
from tests.e2e.system_tools.rocm_cli._constants import AMDGPU_LOADED_RE, AMDKFD_MODULE_RE

logger = logging.getLogger("rocm.test")


@dataclass(frozen=True)
class RocmCliExamination:
    """Reference GPU state plus the parsed ``rocm examine --json`` document.

    Attributes:
        examine:             Parsed JSON document from ``rocm examine --json``.
        reference_devices:   GPUs reported by ``amd-smi static --json``.
        amdgpu_loaded_lsmod:  True if ``lsmod`` shows the ``amdgpu`` module loaded.
        amdkfd_module_present: True if a standalone ``amdkfd`` module is loaded.
    """

    examine: dict
    reference_devices: list[amd_smi.GpuDeviceInfo]
    amdgpu_loaded_lsmod: bool
    amdkfd_module_present: bool


# rocm examine/amd-smi/lsmod report stable data for the lifetime of a test
# session, so the result is cached here instead of re-running these
# subprocesses on every test. A pytest fixture scope of "module"/"session"
# cannot be used instead: this fixture depends on target_executor, which is
# function-scoped by repo convention (it acquires/releases the GPU lock
# around each test), and pytest raises ScopeMismatch if a broader-scoped
# fixture requests a narrower-scoped one.
_cached_examination: RocmCliExamination | None = None


def _amdgpu_loaded(lsmod_output: str) -> bool:
    """Return True if lsmod output shows the amdgpu module loaded or referenced."""
    return bool(AMDGPU_LOADED_RE.search(lsmod_output))


def _amdkfd_module_present(lsmod_output: str) -> bool:
    """Return True if a standalone ``amdkfd`` kernel module is loaded (distinct from ``amdgpu``)."""
    return bool(AMDKFD_MODULE_RE.search(lsmod_output))


def _resolve_amd_smi(target_executor, rock_dir: str) -> str:
    """Return the amd-smi binary path, preferring the rock_dir under test.

    amd-smi is frequently absent from PATH when ROCm is installed to a
    versioned prefix (e.g. ``/opt/rocm-10.3.0``); without resolving it here,
    ``amd_smi.list_devices()`` silently returns no devices and a genuine
    "binary not found" misconfiguration gets misreported as "no GPU".
    """
    if rock_dir:
        candidate = f"{rock_dir.rstrip('/')}/bin/amd-smi"
        if target_executor.run(f'test -x "{candidate}"', timeout=5.0).ok:
            return candidate

    which = target_executor.run("command -v amd-smi", timeout=5.0)
    resolved = (which.stdout or "").strip().splitlines()
    if which.ok and resolved:
        return resolved[-1].strip()

    pytest.fail(
        f"amd-smi found neither at {rock_dir}/bin/amd-smi nor on PATH. It ships with "
        "ROCm, so a node without it is misconfigured rather than out of scope."
    )


class _AmdSmiExecutorProxy:
    """Executor proxy that substitutes a rock_dir-qualified path for bare ``amd-smi`` commands.

    Lets ``framework.rocm.libs.amd_smi`` helpers that hardcode the bare
    ``amd-smi`` command (e.g. ``list_devices``) resolve the ROCm install
    under test even when ``amd-smi`` is not on PATH, without reimplementing
    their JSON parsing.
    """

    def __init__(self, executor, amd_smi_path: str) -> None:
        self._executor = executor
        self._amd_smi_path = amd_smi_path

    def run(self, command: str, *args, **kwargs):
        """Delegate to the wrapped executor, substituting the resolved amd-smi path."""
        if command == "amd-smi" or command.startswith("amd-smi "):
            command = f'"{self._amd_smi_path}"' + command[len("amd-smi") :]
        return self._executor.run(command, *args, **kwargs)


@pytest.fixture
def rocm_cli_examination(target_executor, rock_dir: str) -> RocmCliExamination:
    """Gather amd-smi/lsmod reference state and the parsed ``rocm examine --json`` document.

    The result is cached for the rest of the test session on first success
    (see ``_cached_examination``).

    Fails when amd-smi itself cannot be resolved (misconfigured node), when
    the resolved amd-smi enumerates no GPU on this ``hw.gpu`` node, when
    rocm-cli is unavailable and auto-install is disabled
    (``ROCM_TEST_ROCM_CLI_AUTO_INSTALL=0``), when ``/dev/kfd`` is missing on
    a host amd-smi reports a GPU for, or when ``rocm examine --json`` exits
    non-zero or does not return parseable JSON, since none of these cases
    can be evaluated further.
    """
    global _cached_examination
    if _cached_examination is not None:
        return _cached_examination

    amd_smi_bin = _resolve_amd_smi(target_executor, rock_dir)
    amd_smi_executor = _AmdSmiExecutorProxy(target_executor, amd_smi_bin)
    reference_devices = amd_smi.list_devices(amd_smi_executor)
    if not reference_devices:
        pytest.fail("amd-smi returned no GPUs on a hw.gpu node")

    rocm_cli = ensure_rocm_cli(target_executor)

    if not target_executor.run("test -e /dev/kfd", timeout=30.0).ok:
        pytest.fail("/dev/kfd is missing while amd-smi enumerates a GPU")

    examine_result = target_executor.run(f'"{rocm_cli}" examine --json', timeout=30.0)
    if not examine_result.ok:
        pytest.fail(
            f"'{rocm_cli} examine --json' exited with code {examine_result.exit_code}; "
            "cannot evaluate this case.\n"
            f"stdout: {examine_result.stdout[-2000:]}\nstderr: {examine_result.stderr[-2000:]}"
        )
    try:
        examine = json.loads(examine_result.stdout)
    except json.JSONDecodeError:
        human_readable = target_executor.run(f'"{rocm_cli}" examine', timeout=30.0)
        pytest.fail(
            "'rocm examine --json' did not return parseable JSON; cannot evaluate this case.\n"
            f"json stdout: {examine_result.stdout[:1000]}\n"
            f"human-readable output: {human_readable.stdout[:2000]}"
        )

    lsmod_result = target_executor.run("lsmod", timeout=30.0)
    lsmod_output = lsmod_result.stdout if lsmod_result.ok else ""

    _cached_examination = RocmCliExamination(
        examine=examine,
        reference_devices=reference_devices,
        amdgpu_loaded_lsmod=_amdgpu_loaded(lsmod_output),
        amdkfd_module_present=_amdkfd_module_present(lsmod_output),
    )
    return _cached_examination

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- run rocminfo once and parse its output for test_rocminfo.py."""

from __future__ import annotations

import logging
from pathlib import PurePosixPath
import re
import shlex

import pytest

from tests.common.os_packages import install_packages

logger = logging.getLogger(__name__)

_GPU_LINE_RE = r"Device Type:\s+GPU"
_NO_GPU_MESSAGE = "ROCk module is NOT loaded, possibly no GPU devices"


def _findall(pattern: str, text: str) -> list[str | None]:
    """Per-line re.findall; blank values become None."""
    return [m.strip() or None for line in text.splitlines() for m in re.findall(pattern, line)]


def _per_gpu_agent(pattern: str, text: str) -> list[str]:
    """Last value of *pattern* seen before each GPU Device Type line."""
    values: list[str] = []
    current = None
    for line in text.splitlines():
        found = _findall(pattern, line)
        if found:
            current = found[0]
        if current and re.search(_GPU_LINE_RE, line):
            values.append(current)
    return values


def parse_rocminfo(text: str) -> dict:
    """Parse the fields the rocminfo checks need."""
    return {
        "n_agents": len(_findall(r"^Agent \d+\s*$", text)),
        "gpu_type": _findall(r"^\s*Device Type:\s*(\S+)\s*", text),
        "vendor": _findall(r"^\s*Vendor Name:\s*(.+)\s*", text),
        "l2_cache_size": _findall(r"^\s*L2:\s+(.+)", text),
        "no_gpu_err_msg": _findall(re.escape(_NO_GPU_MESSAGE), text),
        "gpu_marketing_names": _per_gpu_agent(r"^\s*Marketing Name:\s+(.+)", text),
        # Two-space indent picks the agent Name, not the ISA names nested below it.
        "gpu_id": _per_gpu_agent(r"^  Name:\s*(.+)\s*", text),
    }


@pytest.fixture(scope="session")
def _rocminfo_cache() -> dict:
    return {}


@pytest.fixture
def rocminfo_run(target_executor, rock_dir, _rocminfo_cache) -> dict:
    """Run rocminfo once per session; return binary_found, exit_code, output and parsed."""
    if not _rocminfo_cache:
        # rocminfo calls lsmod, which ships in kmod.
        if not target_executor.run("command -v lsmod").ok:
            install_packages(target_executor, ["kmod"])
        rocminfo = shlex.quote(str(PurePosixPath(rock_dir) / "bin" / "rocminfo"))
        binary_found = target_executor.run(f"test -x {rocminfo}").ok
        # Unmasked so every GPU is listed; rocminfo only reads, so no other slot is held.
        result = target_executor.run(f"env -u ROCR_VISIBLE_DEVICES {rocminfo} 2>&1")
        output = (result.stdout or "") + (result.stderr or "")
        logger.info("rocminfo exit=%s, %d output lines", result.exit_code, len(output.splitlines()))
        _rocminfo_cache.update(
            binary_found=binary_found,
            exit_code=result.exit_code,
            output=output,
            parsed=parse_rocminfo(output),
        )
    return _rocminfo_cache

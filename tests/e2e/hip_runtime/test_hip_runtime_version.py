# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_hip_runtime_version.py -- HIP runtime version checks.

Validates:
    1. ``hipRuntimeGetVersion`` returns ``hipSuccess`` and a positive version.
    2. The three places a build states its HIP version agree: ``hipRuntimeGetVersion``, the
       ``HIP_VERSION`` macro of the installed headers (which must encode its own major, minor and
       patch), and ``<rock_dir>/bin/hipconfig --version``.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/hip_runtime/:
    hw.gpu, layer.runtime, ci.nightly, e2e.stack, os.linux

Explicit markers:
    runtime.fast
"""

from __future__ import annotations

import re
import shlex

import pytest

_VERSION_RE = re.compile(r"hipRuntimeGetVersion:\s*rc=0.+version=(\d+)")
_COMPILED_RE = re.compile(r"HIP_VERSION:\s*(\d+)\s+major=(\d+)\s+minor=(\d+)\s+patch=(\d+)")
_HIPCONFIG_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)", re.MULTILINE)


def _encoded(major: int, minor: int, patch: int) -> int:
    """HIP's version encoding, as hip_version.h defines HIP_VERSION."""
    return major * 10_000_000 + minor * 100_000 + patch


@pytest.mark.runtime.fast
def test_hip_runtime_version(target_executor, ld_path: dict, hip_runtime_version_binary: str) -> None:
    """hipRuntimeGetVersion succeeds and reports a positive version."""
    result = target_executor.run(
        shlex.join(["env", f"LD_LIBRARY_PATH={ld_path['LD_LIBRARY_PATH']}", hip_runtime_version_binary]),
        timeout=120.0,
    )
    text = (result.stdout or "") + (result.stderr or "")
    assert result.ok, f"hip_runtime_version failed (exit={result.exit_code}):\n{text[:2000]}"
    match = _VERSION_RE.search(text)
    assert match, f"hipRuntimeGetVersion did not report rc=0 and a version:\n{text[:2000]}"
    assert int(match.group(1)) > 0, f"hipRuntimeGetVersion reported version {match.group(1)}"


@pytest.mark.runtime.fast
def test_hip_runtime_version_consistency(
    target_executor, ld_path: dict, rock_dir: str, hip_runtime_version_binary: str
) -> None:
    """The runtime HIP version equals HIP_VERSION and hipconfig --version."""
    library_path = f"LD_LIBRARY_PATH={ld_path['LD_LIBRARY_PATH']}"
    result = target_executor.run(shlex.join(["env", library_path, hip_runtime_version_binary]), timeout=120.0)
    text = (result.stdout or "") + (result.stderr or "")
    assert result.ok, f"hip_runtime_version failed (exit={result.exit_code}):\n{text[:2000]}"
    runtime, compiled = _VERSION_RE.search(text), _COMPILED_RE.search(text)
    assert runtime, f"hipRuntimeGetVersion did not report rc=0 and a version:\n{text[:2000]}"
    assert compiled, f"hip_runtime_version printed no HIP_VERSION line:\n{text[:2000]}"
    version, major, minor, patch = (int(value) for value in compiled.groups())
    assert version == _encoded(major, minor, patch), f"HIP_VERSION {version} does not encode {major}.{minor}.{patch}"

    config = target_executor.run(
        shlex.join(["env", library_path, f"{rock_dir}/bin/hipconfig", "--version"]),
        timeout=120.0,
    )
    config_text = (config.stdout or "") + (config.stderr or "")
    assert config.ok, f"hipconfig --version failed (exit={config.exit_code}):\n{config_text[:1000]}"
    stated = _HIPCONFIG_RE.search(config.stdout or "")
    assert stated, f"hipconfig --version printed no version:\n{config_text[:1000]}"
    configured = _encoded(*(int(value) for value in stated.groups()))
    assert int(runtime.group(1)) == version == configured, (
        f"HIP versions disagree: hipRuntimeGetVersion {runtime.group(1)}, "
        f"HIP_VERSION {version}, hipconfig --version {stated.group(0)} ({configured})"
    )

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_cmake_path_verifier.py -- ROCm cmake packaging path compliance check.

Validates:
    1. One result per package: hip, amd_comgr, amd-dbgapi, hsakmt and the
       installed math/communication packages. Each cmake config directory must
       exist and must not contain a hardcoded /opt/rocm path outside the
       permitted HIP fallback pattern (HINTS ${ROCM_PATH} PATHS "/opt/rocm").
       miopengemm and rocm-opencl are not checked: TheRock ships no cmake
       package for them.
    2. Every other cmake config directory found under {rocm_dir}/lib/cmake/ is
       scanned the same way. amd_smi and rocprofiler-sdk name /opt/rocm in their
       installed cmake files (product bugs, linked in _KNOWN_HARDCODES): they report
       as xfail, and the test fails once one of them is clean.

Lines are checked with their newline, so a path that ends a
line (``... PATHS /opt/rocm``) is caught. Symlinked directories and files are
followed.

Packages are installed by the session fixture in conftest.py before scanning.
The scan in 2 is dynamic: whatever other cmake subdirectories exist after
installation are verified.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/system_tools/cmake_path_verifier/:
    hw.cpu_only, layer.runtime, ci.nightly, os.linux

Explicit markers (not auto-injected):
    runtime.fast
"""

from __future__ import annotations

import logging
import re

import pytest

from tests.e2e.system_tools.cmake_path_verifier._constants import (
    HARDCODE_PATTERN,
    HIP_ALLOWED_PATTERN,
    PACKAGES_ALWAYS_VERIFY,
    PACKAGES_TO_INSTALL,
)

logger = logging.getLogger("rocm.test")

_RE_HARDCODE = re.compile(HARDCODE_PATTERN)
_RE_HIP_ALLOWED = re.compile(HIP_ALLOWED_PATTERN)

# The packages that get one result each.
_EXPECTED_PACKAGES = PACKAGES_ALWAYS_VERIFY + PACKAGES_TO_INSTALL

# Known product bugs: these packages' installed cmake files name /opt/rocm.
# Strict: a listed package that is installed and clean fails the test, so the entry gets removed.
_KNOWN_HARDCODES = {
    "amd_smi": "https://github.com/ROCm/rocm-systems/issues/17821",
    "rocprofiler-sdk": "https://github.com/ROCm/rocm-systems/issues/17822",
}


def _check_file_for_hardcode(content: str, is_hip: bool) -> list[str]:
    """Return lines that violate the hardcode rule."""
    violations: list[str] = []
    # The pattern needs a character after the path, so keep each line's newline
    # (and give the last line one) to catch a path that ends a line.
    for line in (content + "\n").splitlines(keepends=True):
        if is_hip and _RE_HIP_ALLOWED.search(line):
            continue
        if _RE_HARDCODE.search(line):
            violations.append(line.rstrip("\n"))
    return violations


def _verify_package(executor, package_dir: str, package: str) -> list[str]:
    """Check all cmake files under *package_dir* for hardcoded /opt/rocm paths.

    Returns a list of human-readable violation strings (empty means clean).
    """
    find_result = executor.run(f"find -L {package_dir} -type f")
    if not find_result.ok:
        return [f"find failed (exit={find_result.exit_code}): {(find_result.stderr or '')[:300]}"]

    cmake_files = [p.strip() for p in (find_result.stdout or "").splitlines() if p.strip()]
    if not cmake_files:
        return [f"cmake directory exists but contains no files: {package_dir}"]

    is_hip = package == "hip"
    violations: list[str] = []
    for filepath in cmake_files:
        cat_result = executor.run(f"cat {filepath}")
        if not cat_result.ok:
            violations.append(f"{filepath}: <unreadable: exit={cat_result.exit_code}>")
            continue
        for line in _check_file_for_hardcode(cat_result.stdout or "", is_hip):
            violations.append(f"{filepath}: {line}")
    return violations


@pytest.mark.runtime.fast
@pytest.mark.parametrize("package", _EXPECTED_PACKAGES)
def test_cmake_package(target_executor, rock_dir: str, package: str) -> None:
    """The package's cmake config directory exists and has no hardcoded /opt/rocm path."""
    if not rock_dir:
        pytest.fail(
            "--rock-dir is required for cmake_path_verifier tests. "
            "Pass --rock-dir /path/to/rocm to specify the ROCm installation path."
        )
    package_dir = f"{rock_dir}/lib/cmake/{package}"
    probe = target_executor.run(f"test -d {package_dir}")
    if not probe.ok:
        pytest.fail(f"cmake config directory missing: {package_dir}")
    violations = _verify_package(target_executor, package_dir, package)
    if violations:
        pytest.fail(
            f"{package}: {len(violations)} hardcoded /opt/rocm path(s); packages must use "
            "CMAKE_PREFIX_PATH + find_package():\n" + "\n".join(f"  {v}" for v in violations[:10])
        )


@pytest.mark.runtime.fast
def test_cmake_no_hardcoded_paths(target_executor, rock_dir: str) -> None:
    """Scan the other cmake config directories under {rocm_dir}/lib/cmake/ for hardcoded /opt/rocm paths.

    The packages test_cmake_package covers are skipped here; the rest are discovered from the filesystem.
    """
    if not rock_dir:
        pytest.fail(
            "--rock-dir is required for cmake_path_verifier tests. "
            "Pass --rock-dir /path/to/rocm to specify the ROCm installation path."
        )
    rocm_root = rock_dir
    cmake_root = f"{rocm_root}/lib/cmake"

    # Discover all cmake package subdirectories present after installation.
    list_result = target_executor.run(f"find -L {cmake_root} -maxdepth 1 -mindepth 1 -type d")
    if not list_result.ok:
        pytest.fail(
            f"Failed to list cmake directories under {cmake_root} "
            f"(exit={list_result.exit_code}):\n{(list_result.stderr or '')[:300]}"
        )

    package_dirs = [p.strip() for p in (list_result.stdout or "").splitlines() if p.strip()]
    if not package_dirs:
        pytest.fail(f"No cmake package directories found under {cmake_root}")

    logger.info("found %d cmake package(s) to verify under %s", len(package_dirs), cmake_root)

    all_violations: dict[str, list[str]] = {}
    checked: set[str] = set()
    for package_dir in sorted(package_dirs):
        package = package_dir.rsplit("/", 1)[-1]
        if package in _EXPECTED_PACKAGES:
            continue
        logger.info("checking package=%s", package)
        checked.add(package)
        violations = _verify_package(target_executor, package_dir, package)
        if violations:
            all_violations[package] = violations

    fixed = sorted(pkg for pkg in _KNOWN_HARDCODES if pkg in checked and pkg not in all_violations)
    assert not fixed, f"no hardcoded /opt/rocm path left in {fixed}; remove them from _KNOWN_HARDCODES"
    known = {pkg: all_violations.pop(pkg) for pkg in list(all_violations) if pkg in _KNOWN_HARDCODES}

    if all_violations:
        lines = [
            f"{len(all_violations)} package(s) contain hardcoded /opt/rocm paths.",
            "Packages must use CMAKE_PREFIX_PATH + find_package() — never assume /opt/rocm.",
            "",
        ]
        for pkg, viols in all_violations.items():
            lines.append(f"  {pkg}:")
            for v in viols[:5]:
                lines.append(f"    {v}")
            if len(viols) > 5:
                lines.append(f"    ... and {len(viols) - 5} more")
        pytest.fail("\n".join(lines))

    if known:
        pytest.xfail(
            "known hardcoded /opt/rocm paths: "
            + "; ".join(f"{pkg} ({_KNOWN_HARDCODES[pkg]}): {viols[0]}" for pkg, viols in known.items())
        )
    logger.info("all %d cmake package(s) passed — no hardcoded /opt/rocm paths found", len(package_dirs))

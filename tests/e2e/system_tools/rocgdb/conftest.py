# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Locate rocgdb and its gdb.rocm testsuite in the ROCm install and check the dejagnu tools."""

from __future__ import annotations

from dataclasses import dataclass
import shlex

import pytest

_PROBE = r"""
for gdb in "$ROCK/bin/rocgdb" "$ROCK/lib/llvm/bin/rocgdb" "$ROCK/llvm/bin/rocgdb"; do
  if [ -x "$gdb" ]; then echo "GDB=$gdb"; break; fi
done
if [ -f "$ROCK/tests/rocgdb/gdb/testsuite/configure" ]; then
  echo "SUITE=$ROCK/tests/rocgdb/gdb/testsuite"
else
  suite=$(find "$ROCK" -path '*/rocgdb/gdb/testsuite/configure' -print 2>/dev/null | head -n 1)
  if [ -n "$suite" ]; then echo "SUITE=${suite%/configure}"; fi
fi
for tool in runtest expect tclsh; do
  command -v "$tool" >/dev/null 2>&1 || echo "MISSING=$tool"
done
"""


@dataclass(frozen=True)
class RocgdbSuite:
    """rocgdb and the gdb testsuite it ships with.

    Attributes:
        gdb: Path of the rocgdb executable.
        testsuite: Directory holding the testsuite's ``configure`` script.
    """

    gdb: str
    testsuite: str


@pytest.fixture
def rocgdb_suite(target_executor, rock_dir: str) -> RocgdbSuite:
    """Return rocgdb and its testsuite under ``rock_dir``; fail setup when either, or dejagnu, is missing.

    Args:
        target_executor: Probes the GPU node.
        rock_dir: ROCm install root.

    Returns:
        RocgdbSuite with the executable and testsuite paths on the node.
    """
    result = target_executor.run(f"env ROCK={shlex.quote(rock_dir)} sh -c {shlex.quote(_PROBE)}", timeout=300.0)
    if not result.ok:
        pytest.fail(f"probing {rock_dir} for rocgdb failed (exit={result.exit_code}):\n{(result.stderr or '')[-2000:]}")
    found: dict[str, list[str]] = {}
    for line in (result.stdout or "").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep:
            found.setdefault(key, []).append(value)

    if "GDB" not in found:
        pytest.fail(
            f"rocgdb was not found in {rock_dir}/bin, lib/llvm/bin or llvm/bin; "
            "the ROCm install needs the debug tools (TheRock --debug-tools)"
        )
    if "SUITE" not in found:
        pytest.fail(
            f"the rocgdb testsuite (rocgdb/gdb/testsuite/configure) was not found under {rock_dir}; "
            "the ROCm install needs the rocgdb test artifact (TheRock --debug-tools --tests)"
        )
    if "MISSING" in found:
        pytest.fail(
            "rocgdb needs dejagnu, expect and tcl on the GPU node; "
            f"{', '.join(found['MISSING'])} not found on its PATH. Install them with the distro package manager "
            "(apt-get, dnf or zypper install dejagnu expect tcl)."
        )
    return RocgdbSuite(gdb=found["GDB"][0], testsuite=found["SUITE"][0])

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Locate rocgdb and its gdb.rocm testsuite in the ROCm install and check the dejagnu tools."""

from __future__ import annotations

from dataclasses import dataclass
import re
import shlex

import pytest

# GPUs the gdb.rocm suite is qualified on; anything else skips before rocgdb is probed.
_SUPPORTED_ARCHS = frozenset(
    {"gfx908", "gfx90a", "gfx942", "gfx950", "gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201"}
)
_GFX_RE = re.compile(r"^\s*Name:\s+(gfx[0-9a-f]+)", re.MULTILINE)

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


def _node_arch(target_executor, rock_dir: str, gpu_arch: str | None) -> str:
    """Return the GPU's gfx id: ``--gpu-arch`` when given, otherwise the first GPU agent rocminfo reports."""
    if gpu_arch:
        return gpu_arch.split(":", 1)[0]
    result = target_executor.run(f"{shlex.quote(f'{rock_dir}/bin/rocminfo')}", timeout=120.0)
    match = _GFX_RE.search(result.stdout or "")
    if not result.ok or not match:
        pytest.fail(f"rocminfo did not report a GPU arch (exit={result.exit_code}):\n{(result.stdout or '')[-1500:]}")
    return match.group(1)


@pytest.fixture
def rocgdb_suite(target_executor, rock_dir: str, gpu_arch: str | None) -> RocgdbSuite:
    """Return rocgdb and its testsuite under ``rock_dir``; fail setup when either, or dejagnu, is missing.

    GPUs outside ``_SUPPORTED_ARCHS`` skip before anything is probed.

    Args:
        target_executor: Probes the GPU node.
        rock_dir: ROCm install root.
        gpu_arch: ``--gpu-arch``, if given.

    Returns:
        RocgdbSuite with the executable and testsuite paths on the node.
    """
    arch = _node_arch(target_executor, rock_dir, gpu_arch)
    if arch not in _SUPPORTED_ARCHS:
        pytest.skip(f"the gdb.rocm suite runs on {', '.join(sorted(_SUPPORTED_ARCHS))}; this GPU is {arch}")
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

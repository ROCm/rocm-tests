# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_hipblaslt_heuristic_workspace.py -- hipBLASLt heuristic workspace constraint.

Verifies hipblasLtMatmulAlgoGetHeuristic respects a 4 MB workspace budget
(M=2304, N=4096, K=768, 128 candidates).
Binary: tests/e2e/hipblaslt/src/hipblaslt_heuristic_workspace/hipblaslt_heuristic_workspace.hip
Checks: exit 0 and the binary's PASS line, which it prints only when every hipBLASLt
call succeeded, at least one algorithm came back, and every returned algorithm has a
success state and a workspace within the budget; no workspace violation or crash text
in the output; no fatal library errors in stderr. Runs on gfx942, gfx950 and gfx1250 only.
"""

from __future__ import annotations

import os
import re

import pytest

_PASS_RE = re.compile(r"PASS: All (\d+) returned algorithms respect workspace limit 4194304 bytes\.")

# Any of these anywhere in stdout or stderr fails the test.
_FAIL_RES = [
    re.compile(r"ERROR:.*algorithms violate workspace"),
    re.compile(r"WARNING.*requires.*bytes of workspace.*but only.*bytes are requested"),
]
_CRASH_RES = [
    re.compile(pat, re.IGNORECASE)
    for pat in ("core dumped", "Aborted", "Segmentation fault", "No such file or directory", "EXIT_CODE=134")
]

# Fatal error patterns the hipBLASLt / rocBLAS-lt runtime writes to stderr when
# library files are missing or cannot be loaded.  Any of these in stderr indicates
# a real runtime failure even when the process exits 0.
_FATAL_STDERR_PATTERNS = [
    "hipModuleLoad failed",
    "rocblaslt error:",
    "Cannot read",
    "Could not load",
]


@pytest.mark.os.both
@pytest.mark.runtime.fast
@pytest.mark.usefixtures("hipblaslt_heuristic_workspace_supported")
def test_hipblaslt_heuristic_workspace_constraint(
    target_executor,
    ld_path: dict,
    hipblaslt_heuristic_tensile_lib_path: str,
    hipblaslt_heuristic_workspace_binary: str,
):
    """Validate hipBLASLt heuristic workspace constraint is respected."""
    if os.name == "nt":
        # cmd.exe: no ``env`` command and no LD_LIBRARY_PATH. The runtime DLLs are
        # copied next to the binary by the build, and the SDK ``bin`` is on PATH.
        command = (
            f'set "HIPBLASLT_TENSILE_LIBPATH={hipblaslt_heuristic_tensile_lib_path}"'
            f' && "{hipblaslt_heuristic_workspace_binary}"'
        )
    else:
        ld = ld_path["LD_LIBRARY_PATH"]
        command = (
            f"env LD_LIBRARY_PATH={ld}"
            f" HIPBLASLT_TENSILE_LIBPATH={hipblaslt_heuristic_tensile_lib_path}"
            f" {hipblaslt_heuristic_workspace_binary}"
        )
    result = target_executor.run(command)
    assert result.ok, (
        f"hipblaslt_heuristic_workspace failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:2000]}"
    )
    verdict = _PASS_RE.search(result.stdout)
    assert verdict, (
        f"hipblaslt_heuristic_workspace printed no PASS line:\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:2000]}"
    )
    assert int(verdict.group(1)) >= 1, f"PASS line reports no algorithms:\n{result.stdout[:2000]}"
    output = f"{result.stdout}\n{result.stderr}"
    for pat in _FAIL_RES + _CRASH_RES:
        assert not pat.search(output), (
            f"hipblaslt_heuristic_workspace output matches {pat.pattern!r}:\n"
            f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:2000]}"
        )
    for pat in _FATAL_STDERR_PATTERNS:
        assert pat not in result.stderr, (
            f"Fatal library error detected in stderr (pattern: {pat!r}):\n" f"stderr: {result.stderr[:2000]}"
        )

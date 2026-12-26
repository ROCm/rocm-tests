# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""_workload.py -- shared run helpers for the RCCL unroll-factor test family.

The ``rccl_unroll_test`` binaries (dual-kernel build, perf matrix, and any
future unroll sub-test) are self-validating harnesses that drive ``all_reduce_perf``
under a common environment and print a ``Results: N passed, M failed`` summary.
Centralising the environment builder and the pass-summary pattern here keeps the
per-test files to their unique objective and makes adding another unroll sub-test
a one-liner.
"""

from __future__ import annotations

import re

# Pass summary printed by every self-validating rccl_unroll_test binary.
RESULTS_PASS_RE = re.compile(r"Results:\s*\d+ passed,\s*0 failed")

_RUN_RE = re.compile(r"^\[RUN\s*\]\s+(.+)$")
_PASS_RE = re.compile(r"^\[PASS\]\s+(.+)$")
_SKIP_RE = re.compile(r"^\[SKIP\]\s+(.+?)(?:\s+[\u2014-]\s+(.+))?$")
_RESULTS_RE = re.compile(r"===\s+Results:\s+(\d+)\s+passed,\s+(\d+)\s+failed,\s+(\d+)\s+skipped\s+===")


def unroll_subtest_verdict(output: str, exit_code: int | None) -> tuple[str, str]:
    """Return ``("pass" | "fail" | "skip", detail)`` from an rccl_unroll_test run.

    A sub-test that prints ``[RUN ]`` without a later ``[PASS]`` or ``[SKIP]`` fails.
    The ``Results:`` summary is used only when no sub-test lines were printed.
    """
    unknown = re.search(r"Unknown test:\s*(.+)", output)
    if unknown:
        return "fail", f"Unknown sub-test: {unknown.group(1).strip()}"

    started: list[str] = []
    passed: set[str] = set()
    skipped: dict[str, str] = {}
    for line in output.splitlines():
        stripped = line.strip()
        if m := _RUN_RE.match(stripped):
            started.append(m.group(1).strip())
        elif m := _PASS_RE.match(stripped):
            passed.add(m.group(1).strip())
        elif m := _SKIP_RE.match(stripped):
            skipped[m.group(1).strip()] = (m.group(2) or "").strip()

    failed = [name for name in started if name not in passed and name not in skipped]
    if failed:
        return "fail", f"sub-tests failed: {', '.join(failed)}"
    if passed:
        return "pass", f"passed: {', '.join(sorted(passed))}"
    if skipped:
        return "skip", "; ".join(f"{name}: {why}" if why else name for name, why in skipped.items())

    summary = _RESULTS_RE.search(output)
    if not summary:
        if exit_code not in (0, None):
            return "fail", f"exit code {exit_code}"
        return "fail", "no Results summary in output"
    if int(summary.group(1)) > 0 and int(summary.group(2)) == 0:
        return "pass", summary.group(0)
    return "fail", summary.group(0)


def all_reduce_perf_env(
    *,
    rock_dir: str,
    ld_library_path: str,
    all_reduce_perf: str,
    rccl_lib: str | None = None,
) -> str:
    """Build the ``env ...`` command prefix the rccl_unroll_test binaries expect.

    Reproduces the legacy ``_build_run_command`` environment.  ``rccl_lib`` is
    only required by binaries that ``dlopen`` librccl directly (the dual-kernel
    symbol probe); perf-only binaries omit it.

    Args:
        rock_dir:        ROCm/TheRock install path (``ROCM_PATH``).
        ld_library_path: Value for ``LD_LIBRARY_PATH`` (from the ``ld_path`` fixture).
        all_reduce_perf: Absolute path to the ``all_reduce_perf`` client.
        rccl_lib:        Optional path to ``librccl.so`` (``RCCL_LIB_PATH``).

    Returns:
        A shell ``env K=V ...`` prefix string (no trailing space) to prepend to
        the binary invocation.
    """
    parts = [
        "env",
        "HIP_PLATFORM=amd",
        f"ROCM_PATH={rock_dir}",
        f"LD_LIBRARY_PATH={ld_library_path}",
        "NCCL_DEBUG=INFO",
        "RCCL_TEST_VERBOSE=1",
        f"ALL_REDUCE_PERF_PATH={all_reduce_perf}",
    ]
    if rccl_lib is not None:
        parts.append(f"RCCL_LIB_PATH={rccl_lib}")
    return " ".join(parts)

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""hipSOLVER benchmark sweep.

Runs ``hipsolver-bench`` for getrf, getrs, potrf and potrf_batched across the
four precisions and a range of matrix sizes. Each test function sweeps one
routine and passes when every run exits 0, prints no error text and prints the
``cpu_time`` / ``gpu_time`` result columns.

The default sweep uses three sizes so it stays short. Set
``HIPSOLVER_BENCH_FULL_SWEEP=1`` to run all eight sizes.
"""

from __future__ import annotations

import logging
import os

import pytest

from framework.common.helpers import executor_log_file

logger = logging.getLogger(__name__)

_PRECISIONS = ("d", "s", "c", "z")
_SIZES_DEFAULT = (30, 2048, 4096)
_SIZES_FULL = (30, 2048, 4096, 5504, 5760, 6144, 7744, 8192)
_ITERATIONS = 10
_RUN_TIMEOUT_SECS = 600.0

_PASS_MARKERS = ("cpu_time", "gpu_time")

_FAIL_PATTERNS = (
    "error",
    "Error",
    "fail",
    "FAIL",
    "Memory access fault",
    "Out of memory",
    "abort",
    "Segmentation fault",
)


def _sizes() -> tuple[int, ...]:
    return _SIZES_FULL if os.environ.get("HIPSOLVER_BENCH_FULL_SWEEP", "").strip() == "1" else _SIZES_DEFAULT


def _precisions(func: str) -> tuple[str, ...]:
    """getrs has no double-complex run in the sweep."""
    return tuple(p for p in _PRECISIONS if not (func == "getrs" and p == "z"))


def _args(func: str, precision: str, size: int) -> str:
    if func == "getrs":
        return f"-r {precision} -n {size} --lda {size} -f {func} -i {_ITERATIONS}"
    return f"-r {precision} -m {size} -n {size} --lda {size} -f {func} -i {_ITERATIONS}"


def _fail_lines(text: str) -> list[str]:
    return [line.strip()[:150] for line in text.splitlines() if any(p in line for p in _FAIL_PATTERNS)]


def _sweep(func: str, target_executor, binary_cmd, hipsolver_bench_binary: str, request, framework_config) -> None:
    console_log = executor_log_file(
        framework_config.framework.artifact_dir,
        request.node.name,
        request.node.nodeid,
    )
    console_log.parent.mkdir(parents=True, exist_ok=True)

    failures: list[str] = []
    runs = 0
    with console_log.open("w", encoding="utf-8") as log_fh:
        for precision in _precisions(func):
            for size in _sizes():
                args = _args(func, precision, size)
                result = target_executor.run(binary_cmd(hipsolver_bench_binary, args), timeout=_RUN_TIMEOUT_SECS)
                runs += 1
                log_fh.write(f"=== {args} (exit_code={result.exit_code}) ===\n{result.stdout}\n")
                if result.stderr.strip():
                    log_fh.write(f"--- stderr ---\n{result.stderr}\n")
                log_fh.flush()

                if not result.ok:
                    failures.append(f"{args}: exit code {result.exit_code}")
                    continue
                combined = result.stdout + "\n" + result.stderr
                bad = _fail_lines(combined)
                if bad:
                    failures.append(f"{args}: {bad[0]}")
                elif not all(marker in combined for marker in _PASS_MARKERS):
                    failures.append(f"{args}: result markers {_PASS_MARKERS} not found in output")

    logger.info("[hipsolver-bench] %s: %d run(s), %d failed", func, runs, len(failures))
    assert runs > 0, f"hipsolver-bench {func} never ran"
    assert not failures, f"hipsolver-bench {func}: {len(failures)} of {runs} run(s) failed:\n" + "\n".join(
        f"  -> {f}" for f in failures[:10]
    )


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_hipsolver_bench_getrf(target_executor, binary_cmd, hipsolver_bench_binary, request, framework_config):
    """Sweep hipsolver-bench getrf (LU factorization) over precisions and sizes."""
    _sweep("getrf", target_executor, binary_cmd, hipsolver_bench_binary, request, framework_config)


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_hipsolver_bench_getrs(target_executor, binary_cmd, hipsolver_bench_binary, request, framework_config):
    """Sweep hipsolver-bench getrs (LU solve) over precisions and sizes."""
    _sweep("getrs", target_executor, binary_cmd, hipsolver_bench_binary, request, framework_config)


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_hipsolver_bench_potrf(target_executor, binary_cmd, hipsolver_bench_binary, request, framework_config):
    """Sweep hipsolver-bench potrf (Cholesky factorization) over precisions and sizes."""
    _sweep("potrf", target_executor, binary_cmd, hipsolver_bench_binary, request, framework_config)


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_hipsolver_bench_potrf_batched(target_executor, binary_cmd, hipsolver_bench_binary, request, framework_config):
    """Sweep hipsolver-bench potrf_batched (batched Cholesky) over precisions and sizes."""
    _sweep("potrf_batched", target_executor, binary_cmd, hipsolver_bench_binary, request, framework_config)

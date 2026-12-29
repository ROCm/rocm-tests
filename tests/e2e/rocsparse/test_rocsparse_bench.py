# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""rocSPARSE benchmark sweeps with ``rocsparse-bench``.

One test per routine: csrmv, coomv, ellmv, bsrmv, sellmv, csrmm, csrgemm, csrgeam
and csrsv. Each test runs every case of its routine on every matrix of its
matrix set, one ``rocsparse-bench`` process per case and matrix. A test passes
when every run exits 0 and prints a valid result row. No performance threshold
is applied; the GFlop/s, GB/s and msec of every run are written to a CSV file in
the artifact directory.

The default sweep uses three small matrices so it stays short. Set
``ROCSPARSE_BENCH_FULL_SWEEP=1`` to run every matrix of the routine (24 for
most, 11 for ellmv and 23 for csrsv). The matrices come from
``<rock_dir>/clients/matrices``.
"""

from __future__ import annotations

import csv
import logging
import os
import pathlib
import shlex

import pytest

from framework.common.helpers import executor_log_file
from tests.e2e.rocsparse._rocsparse_bench import (
    DEFAULT_MATRICES,
    TESTS,
    BenchTest,
    parse_result_row,
    to_float,
    validate_row,
)

logger = logging.getLogger(__name__)

_RUN_TIMEOUT_SECS = 900.0
_DEVICE = 0


def _matrices(test: BenchTest) -> tuple[str, ...]:
    if os.environ.get("ROCSPARSE_BENCH_FULL_SWEEP", "").strip() == "1":
        return test.matrices
    return tuple(m for m in test.matrices if m in DEFAULT_MATRICES)


def _quote(path: str) -> str:
    return f'"{path}"' if os.name == "nt" else shlex.quote(path)


def _sweep(
    routine: str,
    target_executor,
    binary_cmd,
    rocsparse_bench_binary: str,
    rocsparse_matrices_dir: str,
    request,
    framework_config,
) -> None:
    test = TESTS[routine]
    matrices = _matrices(test)
    matrices_dir = pathlib.Path(rocsparse_matrices_dir)
    missing = [m for m in matrices if not (matrices_dir / f"{m}.csr").is_file()]
    if missing:
        pytest.fail(f"matrices missing from {matrices_dir}: {', '.join(missing)}")

    console_log = executor_log_file(
        framework_config.framework.artifact_dir,
        request.node.name,
        request.node.nodeid,
    )
    console_log.parent.mkdir(parents=True, exist_ok=True)
    results_csv = console_log.with_name(console_log.stem + "_results.csv")

    failures: list[str] = []
    runs = 0
    with (
        console_log.open("w", encoding="utf-8") as log_fh,
        results_csv.open("w", newline="", encoding="utf-8") as csv_fh,
    ):
        writer = csv.writer(csv_fh)
        writer.writerow(["case", "matrix", "status", "gflops", "gbps", "msec", "reason"])
        for case in test.cases:
            for matrix in matrices:
                args = " ".join(
                    [
                        *case.bench_args(),
                        "--device",
                        str(_DEVICE),
                        "--rocalution",
                        _quote(str(matrices_dir / f"{matrix}.csr")),
                    ]
                )
                result = target_executor.run(binary_cmd(rocsparse_bench_binary, args), timeout=_RUN_TIMEOUT_SECS)
                runs += 1
                log_fh.write(f"=== {case.name} on {matrix} (exit_code={result.exit_code}) ===\n{result.stdout}\n")
                if result.stderr.strip():
                    log_fh.write(f"--- stderr ---\n{result.stderr}\n")
                log_fh.flush()

                row = parse_result_row(result.stdout)
                reasons = (
                    [f"rocsparse-bench exited {result.exit_code}"] if not result.ok else validate_row(case, matrix, row)
                )
                row = row or {}
                writer.writerow(
                    [
                        case.name,
                        matrix,
                        "FAIL" if reasons else "PASS",
                        to_float(row.get("GFlop/s")),
                        to_float(row.get("GB/s")),
                        to_float(row.get("msec")),
                        "; ".join(reasons),
                    ]
                )
                if reasons:
                    failures.append(f"{case.name} on {matrix}: {'; '.join(reasons)}")

    logger.info("[rocsparse-bench] %s: %d run(s), %d failed", routine, runs, len(failures))
    assert runs > 0, f"rocsparse-bench {routine} never ran"
    assert not failures, f"rocsparse-bench {routine}: {len(failures)} of {runs} run(s) failed:\n" + "\n".join(
        f"  -> {f}" for f in failures[:10]
    )


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_rocsparse_bench_csrmv(
    target_executor, binary_cmd, rocsparse_bench_binary, rocsparse_matrices_dir, request, framework_config
):
    """CSR SpMV: five CSR algorithms, 64-bit indices, complex precision."""
    _sweep(
        "csrmv",
        target_executor,
        binary_cmd,
        rocsparse_bench_binary,
        rocsparse_matrices_dir,
        request,
        framework_config,
    )


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_rocsparse_bench_coomv(
    target_executor, binary_cmd, rocsparse_bench_binary, rocsparse_matrices_dir, request, framework_config
):
    """COO SpMV: three COO algorithms, single precision, 64-bit indices, complex precision, transposed A."""
    _sweep(
        "coomv",
        target_executor,
        binary_cmd,
        rocsparse_bench_binary,
        rocsparse_matrices_dir,
        request,
        framework_config,
    )


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_rocsparse_bench_ellmv(
    target_executor, binary_cmd, rocsparse_bench_binary, rocsparse_matrices_dir, request, framework_config
):
    """ELL SpMV: default and ELL algorithms and 64-bit indices, on regular matrices."""
    _sweep(
        "ellmv",
        target_executor,
        binary_cmd,
        rocsparse_bench_binary,
        rocsparse_matrices_dir,
        request,
        framework_config,
    )


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_rocsparse_bench_bsrmv(
    target_executor, binary_cmd, rocsparse_bench_binary, rocsparse_matrices_dir, request, framework_config
):
    """BSR SpMV: 3x3, 4x4 and 8x8 blocks, default and BSR algorithms."""
    _sweep(
        "bsrmv",
        target_executor,
        binary_cmd,
        rocsparse_bench_binary,
        rocsparse_matrices_dir,
        request,
        framework_config,
    )


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_rocsparse_bench_sellmv(
    target_executor, binary_cmd, rocsparse_bench_binary, rocsparse_matrices_dir, request, framework_config
):
    """SELL SpMV: single precision, default and SELL algorithms."""
    _sweep(
        "sellmv",
        target_executor,
        binary_cmd,
        rocsparse_bench_binary,
        rocsparse_matrices_dir,
        request,
        framework_config,
    )


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_rocsparse_bench_csrmm(
    target_executor, binary_cmd, rocsparse_bench_binary, rocsparse_matrices_dir, request, framework_config
):
    """CSR sparse x dense: single, B transposed, 64-bit indices, four SpMM algorithms, 64 columns, row-major B."""
    _sweep(
        "csrmm",
        target_executor,
        binary_cmd,
        rocsparse_bench_binary,
        rocsparse_matrices_dir,
        request,
        framework_config,
    )


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_rocsparse_bench_csrgemm(
    target_executor, binary_cmd, rocsparse_bench_binary, rocsparse_matrices_dir, request, framework_config
):
    """CSR SpGEMM: single precision, double precision with 64-bit indices, C = A*B + D."""
    _sweep(
        "csrgemm",
        target_executor,
        binary_cmd,
        rocsparse_bench_binary,
        rocsparse_matrices_dir,
        request,
        framework_config,
    )


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_rocsparse_bench_csrgeam(
    target_executor, binary_cmd, rocsparse_bench_binary, rocsparse_matrices_dir, request, framework_config
):
    """CSR sparse matrix addition: single, double and complex precision, 64-bit indices."""
    _sweep(
        "csrgeam",
        target_executor,
        binary_cmd,
        rocsparse_bench_binary,
        rocsparse_matrices_dir,
        request,
        framework_config,
    )


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_rocsparse_bench_csrsv(
    target_executor, binary_cmd, rocsparse_bench_binary, rocsparse_matrices_dir, request, framework_config
):
    """CSR triangular solve: lower, upper, unit diagonal, transposed; double precision with 64-bit indices."""
    _sweep(
        "csrsv",
        target_executor,
        binary_cmd,
        rocsparse_bench_binary,
        rocsparse_matrices_dir,
        request,
        framework_config,
    )

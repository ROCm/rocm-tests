# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""rocblas-bench rejects int32 overflow on the default API.

Reported defect: ``rocblas-bench -f dot -r h -n 34359738368`` printed a result row instead of an error. With the
fix, the default API (``--api 0``) accepts ``INT32_MAX`` and rejects anything larger on ``dot``, ``axpy``, ``gemv``
and ``gemm``. The diagnostic names the bad argument and hints at ``--api 1``.

Four checks:

- ``test_int32_max_is_defined_not_wrapped``: ``n = INT32_MAX`` is accepted and gives a plausible row.
- ``test_overflow_rejected_with_api_hint``: every ``n`` past ``INT32_MAX`` is rejected with the hint.
- ``test_customer_command_rejected_verbatim``: the reported command is rejected.
- ``test_diagnostic_names_overflowing_argument``: ``gemv``, ``gemm`` and ``axpy`` name the right argument.

A rejection must return before any allocation. A case that must run but does not fit in device or host memory is
skipped; set ``ROCM_TEST_REQUIRE_BIG_MEM=1`` to fail it instead.

Directory profile ``tests/e2e/rocm_libs`` injects ``os.linux``; the tests declare ``os.both`` so they also run on
Windows.
"""

from __future__ import annotations

import logging
import time

import pytest

logger = logging.getLogger(__name__)

_PRECISIONS = ("s", "d", "h")
# Each value truncates to a different int32. The customer's 2^35 wraps to 0, like 2^32.
_OVERFLOW_VALUES = (2147483648, 2147483649, 4294967295, 4294967296, 4294967297, 34359738368)
_INT32_MAX = 2147483647
_CUSTOMER_N = 34359738368
_SLOW_REJECT_SECONDS = 120

# (id, routine, expected argument, bench arguments, sizes the judge checks the echoed row against)
_DIAG_CASES = [
    (
        "gemv.m2147483648",
        "gemv",
        "m",
        "-f gemv -r s -m 2147483648 -n 4 --lda 2147483648",
        {"n": 4, "m": 2147483648},
    ),
    (
        "gemm.m2147483648",
        "gemm",
        "m",
        "-f gemm -r s -m 2147483648 -n 4 -k 4 --lda 2147483648 --ldc 2147483648",
        {"n": 4, "m": 2147483648, "k": 4},
    ),
    ("axpy.n2147483648", "axpy", "n", "-f axpy -r s -n 2147483648", {"n": 2147483648}),
]


@pytest.mark.runtime.fast
@pytest.mark.os.both
@pytest.mark.parametrize("precision", _PRECISIONS)
def test_int32_max_is_defined_not_wrapped(rocblas_bench, precision: str):
    """``dot`` at ``n = INT32_MAX`` on the default API runs and prints a plausible row."""
    rocblas_bench.require_fit("dot", precision, n=_INT32_MAX)
    text = rocblas_bench.run(f"-f dot -r {precision} -n {_INT32_MAX} -i 1 -j 1")
    verdict = rocblas_bench.judge(text, "dot", precision, "accept", n=_INT32_MAX)
    rocblas_bench.assert_ok(verdict)


@pytest.mark.runtime.fast
@pytest.mark.os.both
@pytest.mark.parametrize("n", _OVERFLOW_VALUES)
@pytest.mark.parametrize("precision", _PRECISIONS)
def test_overflow_rejected_with_api_hint(rocblas_bench, precision: str, n: int):
    """``dot`` with ``n`` past ``INT32_MAX`` is rejected, names ``n`` and hints at ``--api 1``."""
    start = time.monotonic()
    text = rocblas_bench.run(f"-f dot -r {precision} -n {n} -i 1 -j 1")
    elapsed = time.monotonic() - start
    verdict = rocblas_bench.judge(text, "dot", precision, "reject", n=n, expect_arg="n")
    rocblas_bench.assert_ok(verdict)
    if elapsed > _SLOW_REJECT_SECONDS:
        logger.warning("rejecting n=%s took %.0f s; a rejection should return before a kernel launch", n, elapsed)


@pytest.mark.runtime.fast
@pytest.mark.os.both
def test_customer_command_rejected_verbatim(rocblas_bench):
    """The reported command, run exactly as reported (no ``-i``, ``-j`` or ``--api``), is rejected."""
    text = rocblas_bench.run(f"-f dot -r h -n {_CUSTOMER_N}")
    verdict = rocblas_bench.judge(text, "dot", "h", "reject", n=_CUSTOMER_N, expect_arg="n")
    note = ""
    if verdict.verdict == "IMPOSSIBLE_ROW":
        note = "\nThis is the original defect: a build without the fix prints an impossible row for this command."
    rocblas_bench.assert_ok(verdict, extra=note)


@pytest.mark.runtime.fast
@pytest.mark.os.both
@pytest.mark.parametrize(
    ("routine", "expect_arg", "bench_args", "sizes"),
    [case[1:] for case in _DIAG_CASES],
    ids=[case[0] for case in _DIAG_CASES],
)
def test_diagnostic_names_overflowing_argument(
    rocblas_bench, routine: str, expect_arg: str, bench_args: str, sizes: dict
):
    """``gemv``, ``gemm`` and ``axpy`` name the overflowing argument, beyond ``dot``'s ``n``."""
    start = time.monotonic()
    text = rocblas_bench.run(bench_args)
    elapsed = time.monotonic() - start
    verdict = rocblas_bench.judge(text, routine, "s", "reject", expect_arg=expect_arg, **sizes)
    rocblas_bench.assert_ok(verdict)
    if elapsed > _SLOW_REJECT_SECONDS:
        logger.warning("rejecting %s took %.0f s; a rejection should return before a kernel launch", routine, elapsed)

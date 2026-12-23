# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""rocblas-bench accepts sizes past INT32_MAX with ``--api 1`` (ILP64).

The int32-overflow fix tells the user to rerun with ``--api 1``. These tests check that advice works: sizes past
``INT32_MAX`` are accepted, give a plausible row, and for ``dot`` agree with a CPU reference. The companion
``test_rocblas_bench_int32_overflow_cli_validation.py`` covers the default API rejecting the same sizes.

Most cases here need many GiB of device memory. A case that does not fit in device or host memory is skipped, so
a small card runs only the cases that fit. Set ``ROCM_TEST_REQUIRE_BIG_MEM=1`` to fail such a case instead.

Notes on the shapes, kept from the original suite:

- ``gemv`` does not support ``-r h``, so it runs at ``s`` only.
- A tall, skinny ``gemv`` (``m = 2^31 + 8``, ``n = 4``) hung the GPU during development, so the wide, short shape
  (``m = 4``, ``n = 2^31 + 8``) is used. It reaches the same overflow path.
- For ``gemv --transposeA T``, ``--lda`` is still ``m``: BLAS stores ``A`` as ``m`` by ``n`` whatever the
  transpose. ``--lda n`` hangs the GPU, so do not change it.
- ``gemm -r h`` past ``INT32_MAX`` is checked loosely (accept or reject).

Directory profile ``tests/e2e/rocm_libs`` injects ``os.linux``; the tests declare ``os.both`` so they also run on
Windows.
"""

from __future__ import annotations

import os
import re

import pytest

_PRECISIONS = ("s", "d", "h")
_BEYOND_INT32 = (2147483648, 2147483649, 4294967296, 17179869184)
_CUSTOMER_N = 34359738368
_GEMV_M = 4
_GEMV_N = 2147483656
_GEMM_M = 2147483656
# Double precision with small integer inputs keeps the sum exact, so GPU and CPU must match exactly.
_VERIFY_N = int(os.environ.get("ROCM_TEST_ROCBLAS_VERIFY_N", "2147483649"))
_VERIFY_TOL = float(os.environ.get("ROCM_TEST_ROCBLAS_VERIFY_TOL", "1e-12"))
_NUMBER_RE = re.compile(r"^[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?$")


@pytest.mark.runtime.medium
@pytest.mark.os.both
@pytest.mark.parametrize("n", _BEYOND_INT32)
@pytest.mark.parametrize("precision", _PRECISIONS)
def test_dot_accepts_n_beyond_int32(rocblas_bench, precision: str, n: int):
    """``dot --api 1`` accepts ``n`` past ``INT32_MAX`` and prints a plausible row."""
    rocblas_bench.require_fit("dot", precision, n=n)
    text = rocblas_bench.run(f"--api 1 -f dot -r {precision} -n {n} -i 1 -j 1")
    verdict = rocblas_bench.judge(text, "dot", precision, "accept", n=n, api=1)
    rocblas_bench.assert_ok(verdict)


@pytest.mark.runtime.medium
@pytest.mark.os.both
def test_customer_command_accepted_with_api_1(rocblas_bench):
    """The reported command, now with ``--api 1``, runs: ``n = 2^35`` at half precision."""
    rocblas_bench.require_fit("dot", "h", n=_CUSTOMER_N)
    text = rocblas_bench.run(f"--api 1 -f dot -r h -n {_CUSTOMER_N} -i 1 -j 1")
    verdict = rocblas_bench.judge(text, "dot", "h", "accept", n=_CUSTOMER_N, api=1)
    rocblas_bench.assert_ok(verdict)


@pytest.mark.runtime.medium
@pytest.mark.os.both
@pytest.mark.parametrize("trans", ["N", "T"])
def test_gemv_accepts_large_dimension(rocblas_bench, trans: str):
    """``gemv --api 1`` accepts ``n`` past ``INT32_MAX`` at precision ``s``."""
    rocblas_bench.require_fit("gemv", "s", m=_GEMV_M, n=_GEMV_N)
    text = rocblas_bench.run(
        f"--api 1 -f gemv -r s -m {_GEMV_M} -n {_GEMV_N} --transposeA {trans} --lda {_GEMV_M} "
        "--initialization rand_int -i 1 -j 1"
    )
    # At this aspect ratio rocBLAS's own GB/s can be up to 25% off the bytes/time figure. That is a reporting
    # quirk, not the int32 bug, and 30% still catches the original defect.
    verdict = rocblas_bench.judge(text, "gemv", "s", "accept", m=_GEMV_M, n=_GEMV_N, api=1, consistency_tol=0.30)
    rocblas_bench.assert_ok(verdict)


@pytest.mark.runtime.medium
@pytest.mark.os.both
@pytest.mark.parametrize(("precision", "strict"), [("s", True), ("h", False)], ids=["s", "h-loose"])
def test_gemm_accepts_large_dimension(rocblas_bench, precision: str, strict: bool):
    """``gemm --api 1`` with ``m`` past ``INT32_MAX``: ``s`` must be accepted, ``h`` may be accepted or rejected."""
    m, n, k = _GEMM_M, 4, 4
    rocblas_bench.require_fit("gemm", precision, m=m, n=n, k=k)
    text = rocblas_bench.run(
        f"--api 1 -f gemm -r {precision} -m {m} -n {n} -k {k} --lda {m} --ldb {n} --ldc {m} "
        "--initialization rand_int -i 1 -j 1"
    )
    expect = "accept" if strict else "accept_or_reject"
    verdict = rocblas_bench.judge(text, "gemm", precision, expect, m=m, n=n, k=k, api=1)
    if strict:
        rocblas_bench.assert_ok(verdict)
        return
    if verdict.verdict == "REJECTED_AT_BOUNDARY":
        pytest.skip("known: gemm precision h is rejected or does no work beyond INT32_MAX (see module docstring)")
    rocblas_bench.assert_ok(verdict)


def _error_columns(text: str) -> dict[str, str]:
    """Return the ``*error*`` columns of the bench CSV row, by header name."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "rocblas-Gflops" in line and "," in line:
            header = [c.strip() for c in line.split(",")]
            for candidate in lines[i + 1 :]:
                values = [c.strip() for c in candidate.split(",")]
                if len(values) == len(header):
                    return {name: val for name, val in zip(header, values, strict=True) if "error" in name}
            break
    return {}


@pytest.mark.runtime.longevity
@pytest.mark.ci.weekly
@pytest.mark.os.both
def test_dot_matches_cpu_reference_beyond_int32(rocblas_bench):
    """``dot --api 1`` at ``d`` precision matches the bench's CPU reference (``-v 1``) beyond ``INT32_MAX``."""
    rocblas_bench.require_fit("dot", "d", n=_VERIFY_N)
    # A double dot at a couple of billion elements plus the CPU reference is slow.
    text = rocblas_bench.run(
        f"--api 1 -f dot -r d -n {_VERIFY_N} --initialization rand_int -v 1 -i 1 -j 1", timeout=3600.0
    )
    verdict = rocblas_bench.judge(text, "dot", "d", "accept", n=_VERIFY_N, api=1)
    rocblas_bench.assert_ok(verdict)
    errors = _error_columns(text)
    assert errors, (
        f"{verdict}: no error column in the output (was it run with -v 1, or did the bench change its CSV?); "
        "cannot verify the CPU reference matched"
    )
    bad = []
    for name, value in errors.items():
        # A non-numeric value must fail, not read as zero.
        if not _NUMBER_RE.match(value) or abs(float(value)) > _VERIFY_TOL:
            bad.append(f"{name}={value}")
    assert not bad, f"error columns exceed {_VERIFY_TOL}: {', '.join(bad)}"

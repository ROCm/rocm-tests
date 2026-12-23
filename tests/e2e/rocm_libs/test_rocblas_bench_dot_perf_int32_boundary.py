# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""``rocblas-bench dot`` across normal sizes, near ``INT32_MAX`` and past it.

Runs ``dot`` at ``s``, ``d`` and ``h`` in three groups:

- ``test_dot_existing_sizes``: ordinary sizes on the default API.
- ``test_dot_near_int32_max``: sizes up to ``INT32_MAX`` on the default API.
- ``test_dot_ilp64_large_n``: sizes past ``INT32_MAX`` with ``--api 1``.

Every accepted row is checked against a plausibility ceiling, so a row with impossible throughput still fails. The
tests set no performance floor. A case that does not fit in device or host memory is skipped, so a small card runs
only the sizes that fit. Set ``ROCM_TEST_REQUIRE_BIG_MEM=1`` to fail such a case instead.

Directory profile ``tests/e2e/rocm_libs`` injects ``os.linux``; the tests declare ``os.both`` so they also run on
Windows.
"""

from __future__ import annotations

import math

import pytest

_PRECISIONS = ("s", "d", "h")
_EXISTING_SIZES = (1000, 100001, 10000002)
_NEAR_INT32_MAX = (1073741824, 2147482624, 2147483584, 2147483646, 2147483647)
_ILP64_SIZES = (2147483648, 2147483649, 4294967296, 17179869184)
_PERF_ITERS = 20
_PERF_COLD = 5

# (precision, n) pairs for the ILP64 group: every size at every precision, plus 2^35 at half precision.
_ILP64_CASES = [(prec, n) for prec in _PRECISIONS for n in _ILP64_SIZES] + [("h", 34359738368)]


def _is_number(value: str) -> bool:
    try:
        return math.isfinite(float(value))
    except ValueError:
        return False


def _run_dot(rocblas_bench, precision: str, n: int, api: int) -> None:
    """Run one ``dot`` case and check the row is plausible with parsable throughput."""
    rocblas_bench.require_fit("dot", precision, n=n)
    api_args = "--api 1 " if api == 1 else ""
    text = rocblas_bench.run(f"{api_args}-f dot -r {precision} -n {n} -i {_PERF_ITERS} -j {_PERF_COLD}")
    verdict = rocblas_bench.judge(text, "dot", precision, "accept", n=n, api=api)
    rocblas_bench.assert_ok(verdict)
    parse_msg = (
        f"{verdict}: row accepted but rocblas-GB/s or rocblas-Gflops did not parse as a number "
        f"(gbps={verdict.gbps!r}, gflops={verdict.gflops!r})"
    )
    assert _is_number(verdict.gbps), parse_msg
    assert _is_number(verdict.gflops), parse_msg


@pytest.mark.runtime.fast
@pytest.mark.os.both
@pytest.mark.parametrize("n", _EXISTING_SIZES)
@pytest.mark.parametrize("precision", _PRECISIONS)
def test_dot_existing_sizes(rocblas_bench, precision: str, n: int):
    """``dot`` at ordinary sizes on the default API gives a plausible row."""
    _run_dot(rocblas_bench, precision, n, api=0)


@pytest.mark.runtime.medium
@pytest.mark.os.both
@pytest.mark.parametrize("n", _NEAR_INT32_MAX)
@pytest.mark.parametrize("precision", _PRECISIONS)
def test_dot_near_int32_max(rocblas_bench, precision: str, n: int):
    """``dot`` at sizes up to ``INT32_MAX`` on the default API gives a plausible row."""
    _run_dot(rocblas_bench, precision, n, api=0)


@pytest.mark.runtime.medium
@pytest.mark.os.both
@pytest.mark.parametrize(("precision", "n"), _ILP64_CASES, ids=[f"{p}-{n}" for p, n in _ILP64_CASES])
def test_dot_ilp64_large_n(rocblas_bench, precision: str, n: int):
    """``dot --api 1`` at sizes past ``INT32_MAX`` gives a plausible row."""
    _run_dot(rocblas_bench, precision, n, api=1)

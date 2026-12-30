# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- The overhead sub-area of tests/e2e/profiler (cost of profiling on real workloads).

Overrides ``profiler_subarea``: case modules from this package, the sub-area's known defects, and the node-side drivers
(``drivers/``: the baseline-vs-profiled measurement driver, the Python workloads and the trace readers) staged on the
execution node. Variables forwarded to every node command: model and application locations (``ROCM_TEST_PROFILER_*``).
"""

from __future__ import annotations

import pytest

from tests.e2e.profiler._subarea import SubArea
from tests.e2e.profiler.overhead._cases import FORWARDED_ENV, KNOWN_DEFECTS


@pytest.fixture(scope="session")
def profiler_subarea() -> SubArea:
    return SubArea.here(__file__, known_defects=KNOWN_DEFECTS, stage=("drivers",), forward_env=FORWARDED_ENV)

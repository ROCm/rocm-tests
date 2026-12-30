# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Fixtures of the feature-coverage sub-area (tests/e2e/profiler/coverage).

- ``profiler_subarea``: this sub-area (its case modules, known defects, the staged ``drivers`` directory and the
  variables forwarded to the drivers).
- ``lab_cache``: console text of the driver commands run in this session, so cases that share one driver command judge
  one run.
"""

from __future__ import annotations

import pytest

from tests.e2e.profiler._subarea import SubArea
from tests.e2e.profiler.coverage._all import KNOWN_DEFECTS
from tests.e2e.profiler.coverage._cases import CONDITIONAL_KNOWN
from tests.e2e.profiler.coverage._lab import LabCache

FORWARD_ENV = (
    "ROCM_TEST_PROFILER_SPM_BUDGET_FILE",
    "ROCM_TEST_PROFILER_SPM_BUDGET_LOCK",
    "ROCM_TEST_PROFILER_SPM_MAX",
    "ROCM_TEST_PROFILER_TRACED",
    "ROCM_TEST_PROFILER_PERF_LEVEL",
    "ROCM_TEST_PROFILER_JPEG",
)


@pytest.fixture(scope="session")
def profiler_subarea() -> SubArea:
    return SubArea.here(
        __file__,
        known_defects=KNOWN_DEFECTS,
        conditional_known=CONDITIONAL_KNOWN,
        stage=("drivers",),
        forward_env=FORWARD_ENV,
    )


@pytest.fixture(scope="session")
def lab_cache() -> LabCache:
    return LabCache()

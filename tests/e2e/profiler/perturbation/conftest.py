# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- the perturbation and stability sub-area of tests/e2e/profiler (node-side drivers in drivers/)."""

from __future__ import annotations

import pytest

from tests.e2e.profiler._subarea import SubArea
from tests.e2e.profiler.perturbation._cases import KNOWN_DEFECTS


@pytest.fixture(scope="session")
def profiler_subarea() -> SubArea:
    return SubArea.here(__file__, known_defects=KNOWN_DEFECTS, stage=("drivers", "workloads"))

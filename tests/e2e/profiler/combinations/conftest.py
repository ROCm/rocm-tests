# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Sub-area fixture of tests/e2e/profiler/combinations/ (rocprofv3 feature combinations).

The node-side runner and its catalog (``drivers/``) are staged on the execution node; the cases' known defects are the
area's plus this sub-area's (``_cases.KNOWN_DEFECTS``).
"""

from __future__ import annotations

import pytest

from tests.e2e.profiler._subarea import SubArea
from tests.e2e.profiler.combinations._cases import KNOWN_DEFECTS


@pytest.fixture(scope="session")
def profiler_subarea() -> SubArea:
    return SubArea.here(__file__, known_defects=KNOWN_DEFECTS, stage=("drivers",))

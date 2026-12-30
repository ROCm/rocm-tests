# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- the fidelity sub-area: its case modules, known defects, node-side drivers and forwarded variables."""

from __future__ import annotations

import pytest

from tests.e2e.profiler._subarea import SubArea
from tests.e2e.profiler.fidelity._cases import FORWARDED, KNOWN_DEFECTS


@pytest.fixture(scope="session")
def profiler_subarea() -> SubArea:
    return SubArea.here(__file__, known_defects=KNOWN_DEFECTS, stage=("drivers",), forward_env=FORWARDED)

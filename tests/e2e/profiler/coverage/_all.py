# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Every feature-coverage case and known defect of the sub-area (the tables of ``_cases.py`` and ``_cases_node.py``)."""

from __future__ import annotations

from tests.e2e.profiler.coverage import _cases, _cases_node

CASES = (*_cases.CASES, *_cases_node.CASES)
KNOWN_DEFECTS = {**_cases.KNOWN_DEFECTS, **_cases_node.KNOWN_DEFECTS}

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Every feature-coverage case and known defect of the sub-area (the table of ``_cases.py``)."""

from __future__ import annotations

from tests.e2e.profiler.coverage import _cases

CASES = tuple(_cases.CASES)
KNOWN_DEFECTS = dict(_cases.KNOWN_DEFECTS)

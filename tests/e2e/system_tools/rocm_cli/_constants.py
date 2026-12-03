# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""_constants.py -- Constants for rocm_cli tests."""

from __future__ import annotations

import re

# lsmod's first column is the module name; match "amdkfd" exactly so a
# differently-named or substring-matching module is never mistaken for it.
AMDKFD_MODULE_RE: re.Pattern[str] = re.compile(r"^amdkfd\s", re.MULTILINE)

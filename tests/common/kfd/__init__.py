# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Shared KFD (Kernel Fusion Driver / kfdtest) test-suite helpers.

Mirrors the ``tests/common/criu/`` pattern. Import from here in any conftest
that needs to build or run the kfdtest GTest suite.

Public surface:
    - :func:`build_kfdtest_binary` — sparse-clone libhsakmt and CMake-build kfdtest.
    - :func:`find_kfdtest_binary` — locate a pre-installed kfdtest binary.
"""

from __future__ import annotations

from .installer import build_kfdtest_binary, find_kfdtest_binary

__all__ = [
    "build_kfdtest_binary",
    "find_kfdtest_binary",
]

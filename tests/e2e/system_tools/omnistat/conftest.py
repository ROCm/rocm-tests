# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fixtures for the Omnistat 1.16 extras system tests."""

from __future__ import annotations

from typing import Any

import pytest

from tests.e2e.system_tools.omnistat._helpers import ensure_prepared, run_action

_PREPARED_KEYS: set[str] = set()
_ST01_CACHE: dict[str, dict[str, Any]] = {}


@pytest.fixture
def omnistat_ready(target_executor, rock_dir: str, ld_path: dict) -> None:
    """Prepare the pinned Omnistat 1.16.0 environment once per ROCm path on the target node."""
    if rock_dir not in _PREPARED_KEYS:
        ensure_prepared(target_executor, rock_dir, ld_path)
        _PREPARED_KEYS.add(rock_dir)


@pytest.fixture
def st01_bundle(  # pylint: disable=redefined-outer-name
    omnistat_ready, target_executor, rock_dir: str, ld_path: dict
) -> dict[str, Any]:
    """Run ST-01 and evaluate ST-01/ST-04 TSDB queries once per ROCm path."""
    del omnistat_ready
    if rock_dir not in _ST01_CACHE:
        _ST01_CACHE[rock_dir] = run_action(target_executor, rock_dir, ld_path, "st01_st04")
    return _ST01_CACHE[rock_dir]

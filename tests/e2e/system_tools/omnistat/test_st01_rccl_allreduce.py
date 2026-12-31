# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""ST-01: user-mode RCCL live AllReduce to TSDB RCCL series."""

from __future__ import annotations

from typing import Any

import pytest

from tests.e2e.system_tools.omnistat._helpers import check_subtest


@pytest.mark.runtime.medium
def test_st01_allreduce_ran(st01_bundle: dict[str, Any]) -> None:
    """Live AllReduce completes under user-mode RCCL tracing."""
    check_subtest(st01_bundle, "test_st01_allreduce_ran")


@pytest.mark.runtime.medium
def test_st01_rmsjob_info(st01_bundle: dict[str, Any]) -> None:
    """rmsjob_info is present in VictoriaMetrics for the localjob id."""
    check_subtest(st01_bundle, "test_st01_rmsjob_info")


@pytest.mark.runtime.medium
def test_st01_rccl_collectives(st01_bundle: dict[str, Any]) -> None:
    """omnistat_rccl_collective_count joins with rmsjob_info after AllReduce."""
    check_subtest(st01_bundle, "test_st01_rccl_collectives")

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""ST-04: Grafana job-dashboard RCCL PromQL joined with rmsjob_info."""

from __future__ import annotations

from typing import Any

import pytest

from tests.e2e.system_tools.omnistat._helpers import check_subtest


@pytest.mark.runtime.fast
def test_st04_collective_rate(st01_bundle: dict[str, Any]) -> None:
    """Collective rate PromQL is non-empty after ST-01."""
    check_subtest(st01_bundle, "test_st04_collective_rate")


@pytest.mark.runtime.fast
def test_st04_size_bucket_bytes(st01_bundle: dict[str, Any]) -> None:
    """Size-bucket bytes PromQL is non-empty after ST-01."""
    check_subtest(st01_bundle, "test_st04_size_bucket_bytes")


@pytest.mark.runtime.fast
def test_st04_late_records(st01_bundle: dict[str, Any]) -> None:
    """Late-records PromQL returns a series after ST-01."""
    check_subtest(st01_bundle, "test_st04_late_records")


@pytest.mark.runtime.fast
def test_st04_per_card_counts(st01_bundle: dict[str, Any]) -> None:
    """Per-card last_over_time PromQL is non-empty after ST-01."""
    check_subtest(st01_bundle, "test_st04_per_card_counts")


@pytest.mark.runtime.fast
def test_st04_allreduce_table(st01_bundle: dict[str, Any]) -> None:
    """AllReduce table PromQL is non-empty after ST-01."""
    check_subtest(st01_bundle, "test_st04_allreduce_table")


@pytest.mark.runtime.fast
def test_st04_allgather_table(st01_bundle: dict[str, Any]) -> None:
    """AllGather table PromQL is non-empty after ST-01 AllGather."""
    check_subtest(st01_bundle, "test_st04_allgather_table")

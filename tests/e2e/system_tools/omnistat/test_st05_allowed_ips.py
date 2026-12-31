# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""ST-05: live collector allowed_ips exact match vs prefix/neighbor rejection."""

from __future__ import annotations

import pytest

from tests.e2e.system_tools.omnistat._helpers import check_status, run_action


@pytest.mark.runtime.fast
def test_st05_exact_allow_and_prefix_neighbors(omnistat_ready, target_executor, rock_dir: str, ld_path: dict) -> None:
    """Exact allowed_ips match returns 200 while prefix and neighbor IPs return 403."""
    del omnistat_ready
    check_status(
        run_action(target_executor, rock_dir, ld_path, "st05_allowed_ips"),
        "test_st05_exact_allow_and_prefix_neighbors",
    )

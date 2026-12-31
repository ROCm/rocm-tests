# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""ST-03: RCCL card labels follow visible-device masking."""

from __future__ import annotations

import pytest

from tests.e2e.system_tools.omnistat._helpers import check_status, run_action


@pytest.mark.runtime.medium
@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count(2)
def test_st03_card_labels_match_visible_devices(omnistat_ready, target_executor, rock_dir: str, ld_path: dict) -> None:
    """RCCL card labels match the single unmasked GPU without leaking hidden GPUs."""
    del omnistat_ready
    check_status(
        run_action(target_executor, rock_dir, ld_path, "st03_device_mask"),
        "test_st03_card_labels_match_visible_devices",
    )

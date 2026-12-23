# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""GPU order and thread-traced GPUs of the multi-GPU workload (combo_mgpu): MX6, S3 and case 310 use the same plan."""

from __future__ import annotations

import random


def plan(gpus, seed):
    """(order, selected): the acquired GPUs shuffled with *seed*, and up to 3 of them for thread trace (node-order
    indexes; one fewer than the GPUs, at least one)."""
    order = list(gpus)
    random.Random(seed).shuffle(order)  # nosec B311 - a reproducible GPU order, not security
    n = len(order)
    pick = sorted({order[min(1, n - 1)], order[n // 2], order[-1]})[: max(1, min(3, n - 1))] if n else []
    return order, pick

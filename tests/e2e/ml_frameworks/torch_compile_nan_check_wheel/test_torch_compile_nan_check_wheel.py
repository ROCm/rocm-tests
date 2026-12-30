# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""torch.compile must not produce NaN on amd/ReasonLite-0.6B with the ROCm torch wheels.

Directory profile ``tests/e2e/ml_frameworks/torch_compile_nan_check_wheel``
injects ``hw.gpu``, ``layer.ml_framework``, ``ci.nightly``, ``e2e.stack`` and
``os.linux``. ``runtime.*`` is declared on the test.
"""

from __future__ import annotations

import pytest


@pytest.mark.runtime.medium
def test_torch_compile_nan_check_wheel(torch_nan_failure: str | None) -> None:
    assert torch_nan_failure is None, torch_nan_failure

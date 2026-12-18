# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- binds the shared KFD / MES fixtures to this test."""

from __future__ import annotations

import pytest

from tests.common.kfd_mes.fixtures import (  # noqa: F401  (fixtures used by the test module)
    kfd_mes_binary,
    kfd_mes_build_dir,
    kfd_mes_env,
    kfd_mes_partition,
)
from tests.common.kfd_mes.steps import KfdMesSpec
from tests.e2e.kfd.kfd_mes_dpx_8node_dual_domain_isolation._constants import SPEC


@pytest.fixture(scope="module")
def kfd_mes_spec() -> KfdMesSpec:
    """Spec for this test directory."""
    return SPEC

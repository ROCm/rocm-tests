# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""FBGEMM TBE UVM FP16 cache test fixtures.

Provides session-scoped fixtures for cloning, license-checking, and accessing
the FBGEMM repository. The clone is bind-mounted into the PyTorch container
for benchmark and cache-correctness test execution.
"""

from __future__ import annotations

import logging
import pathlib

import pytest

from framework.common.workspace_layout import REMOTE_WORKSPACE_DIR
from tests.e2e.ml_frameworks.fbgemm._constants import FBGEMM_REF, FBGEMM_REPO

logger = logging.getLogger(__name__)

# Container workspace root: bind-mounted output/ tree.
_CONTAINER_WORKSPACE = f"/mnt/{REMOTE_WORKSPACE_DIR}"


@pytest.fixture(scope="session")
def fbgemm_repo(external_build, compiler_build_dir: str) -> pathlib.Path:
    """Clone FBGEMM once per session; return the checkout path.

    Clones FBGEMM at ref ``FBGEMM_REF`` (v1.8.0 by default) into the external
    build cache under the compiler output directory. Verifies the LICENSE file
    is present (Apache-2.0) to gate on OSS compliance before proceeding.

    Args:
        external_build: Framework's external_build fixture (clone_repo, assert_license_present).
        compiler_build_dir: Root output directory for all test artifacts.

    Returns:
        pathlib.Path: Absolute path to the FBGEMM checkout on the controller host.

    Raises:
        AssertionError: If the LICENSE file is not found in the checkout.
    """
    dest = pathlib.Path(compiler_build_dir) / "fbgemm"
    repo = external_build.clone_repo(
        FBGEMM_REPO,
        dest,
        ref=FBGEMM_REF,
        timeout=300.0,  # Clone timeout (seconds).
    )
    external_build.assert_license_present(repo)
    logger.info("FBGEMM cloned to: %s", repo)
    return pathlib.Path(repo)


@pytest.fixture(scope="session")
def fbgemm_container_path() -> str:
    """Return the in-container bind-mount path for FBGEMM.

    The FBGEMM checkout is bind-mounted from the host output/ tree into
    the container. This fixture returns the container-side path that tests
    use to reference FBGEMM inside the container.

    Returns:
        str: Path as seen inside the container.
    """
    return f"{_CONTAINER_WORKSPACE}/external/fbgemm"

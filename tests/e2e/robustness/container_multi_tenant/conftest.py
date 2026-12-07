# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fixtures for container multi-tenant robustness tests.

Provides the Docker image build fixture and optional amd-smi binary resolution
for the container multi-tenant GPU robustness test suite.
"""

import os
import shlex

import pytest

_TEST_AREA_DIR = os.path.dirname(os.path.abspath(__file__))
_IMAGE_NAME = "container_multi_tenant:latest"
_DEFAULT_GPU_ARCH = "gfx942"


@pytest.fixture(scope="session")
def docker_image(target_executor, gpu_arch) -> str:
    """Build the container multi-tenant Docker image on the target node.

    Returns:
        The Docker image name tag to use in subsequent docker run calls.
    """
    arch = gpu_arch or _DEFAULT_GPU_ARCH
    build_ctx = shlex.quote(_TEST_AREA_DIR)
    dockerfile = shlex.quote(os.path.join(_TEST_AREA_DIR, "src", "Dockerfile"))
    arch_q = shlex.quote(arch)
    image_q = shlex.quote(_IMAGE_NAME)

    result = target_executor.run(
        f"docker build -f {dockerfile} -t {image_q} --build-arg GPU_ARCH={arch_q} {build_ctx}",
        timeout=1800.0,
    )
    assert result.ok, (
        f"Docker build failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:3000]}\nstderr: {result.stderr[:1000]}"
    )
    return _IMAGE_NAME


@pytest.fixture
def amd_smi_binary(target_executor, rock_dir: str) -> str | None:
    """Resolve the amd-smi binary path on the target node.

    Tries rock_dir/bin/amd-smi first, then /usr/bin/amd-smi. Returns None
    (and skips the VRAM metric) rather than failing — amd-smi is optional.

    Returns:
        Absolute path to amd-smi if found, else None.
    """
    candidates = []
    if rock_dir:
        candidates.append(f"{rock_dir.rstrip('/')}/bin/amd-smi")
    candidates.append("/opt/rocm/bin/amd-smi")

    for path in candidates:
        check = target_executor.run(f"test -x {path}", timeout=15)
        if check.ok:
            return path

    return None

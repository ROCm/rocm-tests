# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fixtures for container multi-tenant robustness tests.

Provides the Docker image build fixture and optional amd-smi binary resolution
for the container multi-tenant GPU robustness test suite.
"""

from pathlib import Path, PurePosixPath
import shlex

import pytest

_TEST_AREA_DIR = Path(__file__).resolve().parent
_IMAGE_NAME = "container_multi_tenant:latest"


def _detect_gpu_arch(target_executor, rock_dir: str) -> str:
    """Detect the visible GPU architecture with rocm_agent_enumerator."""
    enumerators = []
    if rock_dir:
        enumerators.append(PurePosixPath(rock_dir) / "bin" / "rocm_agent_enumerator")
    enumerators.append(PurePosixPath("rocm_agent_enumerator"))

    errors = []
    for enumerator in enumerators:
        result = target_executor.run(f"{shlex.quote(str(enumerator))} -name", timeout=30)
        names = [line.strip() for line in result.stdout.splitlines() if line.strip().startswith("gfx")]
        if result.ok and names:
            return names[0]
        errors.append(
            f"{enumerator}: exit={result.exit_code}, "
            f"stdout={result.stdout[:500]!r}, stderr={result.stderr[:500]!r}"
        )

    pytest.fail("Could not detect GPU architecture with rocm_agent_enumerator:\n" + "\n".join(errors))


@pytest.fixture
def docker_image(target_executor, gpu_arch, rock_dir: str) -> str:
    """Build the container multi-tenant Docker image on the target node.

    Returns:
        The Docker image name tag to use in subsequent docker run calls.
    """
    arch = gpu_arch or _detect_gpu_arch(target_executor, rock_dir)

    build_ctx = shlex.quote(str(_TEST_AREA_DIR))
    dockerfile = shlex.quote(str(_TEST_AREA_DIR / "src" / "Dockerfile"))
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
    candidates: list[PurePosixPath] = []
    if rock_dir:
        candidates.append(PurePosixPath(rock_dir) / "bin" / "amd-smi")
    candidates.append(PurePosixPath("/opt/rocm/bin/amd-smi"))

    for path in candidates:
        check = target_executor.run(f"test -x {shlex.quote(str(path))}", timeout=15)
        if check.ok:
            return str(path)

    return None

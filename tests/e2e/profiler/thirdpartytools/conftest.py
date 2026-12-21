# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Fixtures for tests/e2e/profiler/thirdpartytools/.

The vLLM Docker image is configured via ``VLLM_DOCKER_IMAGE`` (or
``VLLM_CONTAINER_IMAGE``), defaulting to ``rocm/vllm:latest``, and managed by
the framework's ``ContainerExecutor`` via ``@pytest.mark.container(...)``.

Model loading follows the area's offline pinned-revision rule
(``tests/e2e/profiler/_hf.py``): TinyLlama is pinned at
``fe8a4ea1ffedaf415f4da2f062534de366a451e6`` and loaded with ``HF_HUB_OFFLINE=1``
from the node's Hugging Face cache.
"""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from tests.e2e.profiler._hf import TINYLLAMA, Model

DEFAULT_VLLM_IMAGE = "rocm/vllm:latest"
VLLM_MODEL = Model(TINYLLAMA.default, "VLLM_TEST_MODEL")


def resolve_vllm_image() -> str:
    """Resolve the vLLM Docker image string from environment or default."""
    return os.environ.get("VLLM_DOCKER_IMAGE") or os.environ.get("VLLM_CONTAINER_IMAGE") or DEFAULT_VLLM_IMAGE


@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef, request):
    """Convert container pull/run setup errors into BLOCKED skips for this suite."""
    outcome = yield
    if fixturedef.argname == "target_executor" and outcome.excinfo is not None:
        exc_type, exc_val, _ = outcome.excinfo
        msg = str(exc_val)
        if exc_type is RuntimeError and ("Failed to start container" in msg or "Failed to pull container image" in msg):
            outcome.force_exception(pytest.skip.Exception(f"BLOCKED: {msg}"))


@pytest.fixture
def require_docker(request: pytest.FixtureRequest) -> None:
    """Skip with BLOCKED before container setup when docker or its daemon is unavailable locally."""
    if request.config.getoption("--remote-node", default=None):
        return
    if shutil.which("docker") is None:
        pytest.skip("BLOCKED: node tool docker is not available")
    try:
        res = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        pytest.skip(f"BLOCKED: docker daemon check failed: {exc}")
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip().splitlines()
        msg = detail[-1] if detail else f"exit={res.returncode}"
        pytest.skip(f"BLOCKED: docker daemon is not accessible ({msg})")


@pytest.fixture(scope="session")
def vllm_model_spec() -> tuple[str, str]:
    """Return ``(model_id, revision)`` honoring ``VLLM_TEST_MODEL`` / ``ROCM_TEST_PROFILER_HF_LLAMA``."""
    if os.environ.get("VLLM_TEST_MODEL"):
        return VLLM_MODEL.resolve()
    return TINYLLAMA.resolve()

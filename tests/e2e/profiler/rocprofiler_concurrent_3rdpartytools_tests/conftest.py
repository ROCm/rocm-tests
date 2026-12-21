# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Fixtures for tests/e2e/profiler/rocprofiler_concurrent_3rdpartytools_tests/.

The vLLM Docker image is configured via ``VLLM_DOCKER_IMAGE`` (or
``VLLM_CONTAINER_IMAGE``), defaulting to ``rocm/vllm:latest``, and managed by
the framework's ``ContainerExecutor`` via ``@pytest.mark.container(...)``.
"""

from __future__ import annotations

import os

import pytest

DEFAULT_VLLM_IMAGE = "rocm/vllm:latest"
DEFAULT_VLLM_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def resolve_vllm_image() -> str:
    """Resolve the vLLM Docker image string from environment or default."""
    return os.environ.get("VLLM_DOCKER_IMAGE") or os.environ.get("VLLM_CONTAINER_IMAGE") or DEFAULT_VLLM_IMAGE


@pytest.fixture(scope="session")
def vllm_model() -> str:
    """Hugging Face model id to serve and benchmark (override with VLLM_TEST_MODEL)."""
    return os.environ.get("VLLM_TEST_MODEL") or DEFAULT_VLLM_MODEL

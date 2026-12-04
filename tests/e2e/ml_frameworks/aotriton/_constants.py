# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run-time constants for the PyTorch AOTriton attention test area."""

from __future__ import annotations

import shlex

# ROCm fork of PyTorch. The provisioned wheel's torch.version.git_version names a commit in it.
PYTORCH_URL = "https://github.com/ROCm/pytorch.git"

# Cone-mode sparse checkout: the root files (pytest.ini, LICENSE) plus these trees. There is no torch/
# directory, so the checkout root on sys.path cannot shadow the installed wheel.
SPARSE_DIRS = ("test", ".ci/docker")

SUITE_FILE = "test/test_transformers.py"
CI_REQUIREMENTS = ".ci/docker/requirements-ci.txt"
REQUIRED_FILES = ("pytest.ini", "test/conftest.py", SUITE_FILE, CI_REQUIREMENTS)

# Every GPU on the node (hw.multi_gpu); target_executor owns the allocation.
GPU_COUNT_ARG = "all"

# Cap on the pytest process, enforced on the node by coreutils timeout: exit 124, or 137 once the
# grace period ends in SIGKILL.
PYTEST_TIMEOUT_SECS = 7200
PYTEST_KILL_GRACE_SECS = 60
TIMEOUT_EXIT_CODES = (124, 137)
# Executor wall clock for the suite command: the pytest cap, the kill grace and the JUnit read-back.
RUN_TIMEOUT = float(PYTEST_TIMEOUT_SECS + 300)

CI_DEPS_TIMEOUT = 1800.0
GIT_TIMEOUT = 600.0
PROBE_TIMEOUT = 300.0

# Optional torch line such as "2.14"; unset or "newest" accepts the provisioned torch.
TORCH_SERIES_ENV = "ROCM_TEST_TORCH_SERIES"

# CI markers are removed rather than cleared, because blank values still add CI-only skips. PYTHONPATH
# is removed so nothing outside the managed environment shadows the wheel.
_SUITE_UNSET = ("CIRCLECI", "GITHUB_ACTIONS", "PYTHONPATH")
_SUITE_VARS = {
    "PYTORCH_TESTING_DEVICE_ONLY_FOR": "cuda",
    "PYTORCH_TEST_WITH_ROCM": "1",
    "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": "0",
}


def suite_env(ld_library_path: str) -> str:
    """Return the ``env`` prefix for every command that runs the provisioned interpreter.

    The torch probes, the CI requirements install and the suite share it, so the import guard sees the
    same ``sys.path`` and libraries as the suite.

    Args:
        ld_library_path: ``LD_LIBRARY_PATH`` from the ``ld_path`` fixture.

    Returns:
        A shell-quoted ``env -u NAME ... NAME=value ...`` prefix.
    """
    unset = " ".join(f"-u {name}" for name in _SUITE_UNSET)
    values = {"LD_LIBRARY_PATH": ld_library_path, **_SUITE_VARS}
    assign = " ".join(f"{name}={shlex.quote(value)}" for name, value in values.items())
    return f"env {unset} {assign}"

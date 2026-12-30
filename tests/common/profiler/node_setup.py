# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Once-per-session setup of the execution node, done before the first profiler case takes its GPU slot.

setup_executor(config, cmake_executor): the executor for that work: the framework's session executor of the remote node
(the one the build uses), the framework's local CPU executor in local mode, None where the case's own executor must be
used (--no-gpu, --container-mode: the node is only known through the slot). The trace processor: the node helper's
``trace-processor`` (node_helper/trace_processor.py, a pinned Perfetto release); downloads follow the framework's
package policy (ROCM_TEST_PKG_ON_MISSING, as gdb does); ``tp_property`` is the session property's value.
"""

from __future__ import annotations

from tests.common.profiler.node_helper.trace_processor import TP_ENV, VERSION
from tests.common.profiler.stack_capture import install_policy

__all__ = ["TP_ENV", "VERSION", "setup_executor", "tp_download_allowed", "tp_property"]


def setup_executor(config, cmake_executor):
    """The executor of the pre-slot setup, or None when it must wait for the case's own executor."""
    if config.getoption("--no-gpu", default=False) or config.getoption("--container-mode", default=False):
        return None
    if cmake_executor is not None:
        return cmake_executor
    from framework.executors.cpu_executor import CpuExecutor  # local, no GPU binding (no slot is held yet)

    return CpuExecutor(stream_stderr=False)


def tp_download_allowed(env_policy: str | None = None) -> bool:
    """The pinned trace processor may be downloaded when the framework's package policy installs missing tools."""
    return install_policy(env_policy) == "install"


def tp_property(tp: dict) -> str:
    """'yes: <path> (<source>, <version>)' or 'no: <reason>'."""
    if tp.get("path"):
        return f"yes: {tp['path']} ({tp.get('source', '?')}, {tp.get('version', VERSION)})"
    return f"no: {tp.get('reason') or 'no reason given'}"

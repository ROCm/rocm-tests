# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Locate the rocm-debug-agent self-test shipped with the ROCm install and check its prerequisites."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePosixPath
import shlex

import pytest


@dataclass(frozen=True)
class DebugAgentRunner:
    """The packaged ``run-test.py`` and the directory it is pointed at.

    Attributes:
        script: Path of ``run-test.py`` inside the ROCm install.
        test_dir: Directory holding ``rocm-debug-agent-test``; passed as the runner's only argument.
    """

    script: str
    test_dir: str


@pytest.fixture
def debug_agent_runner(target_executor, rock_dir: str) -> DebugAgentRunner:
    """Return the packaged runner under ``rock_dir``.

    Fails when the runner is missing (the install lacks the rocr-debug-agent test artifact) or when ``readelf`` is
    not on the node's ``PATH``: the runner reports its code-object checks as UNSUPPORTED instead of failing without it.

    Args:
        target_executor: Probes the GPU node.
        rock_dir: ROCm install root.

    Returns:
        DebugAgentRunner for the packaged layout, or for the older ``src/rocm-debug-agent-test`` layout.
    """
    root = PurePosixPath(rock_dir)
    packaged = root / "tests" / "rocm-debug-agent"
    older = root / "src" / "rocm-debug-agent-test"
    if target_executor.run(f"test -f {shlex.quote(str(packaged / 'run-test.py'))}").ok:
        runner = DebugAgentRunner(script=str(packaged / "run-test.py"), test_dir=str(packaged))
    elif target_executor.run(f"test -f {shlex.quote(str(older / 'run-test.py'))}").ok:
        runner = DebugAgentRunner(script=str(older / "run-test.py"), test_dir=str(root / "bin"))
    else:
        pytest.fail(
            f"rocm-debug-agent run-test.py was not found in {packaged} or {older}; "
            "the ROCm install needs the rocr-debug-agent test artifact (TheRock --debug-tools)"
        )
    if not target_executor.run("command -v readelf").ok:
        pytest.fail("readelf (binutils) is not on PATH on the test node; the debug-agent runner needs it")
    return runner

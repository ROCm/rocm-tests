# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a profiler case gets: the node helper, a fresh work directory, staged sources, built programs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import logging
import os
import posixpath

from tests.common.profiler.command import join
from tests.common.profiler.node import ProfilerNode, RunResult
from tests.e2e.profiler._constants import KEEP_OUTPUTS_ENV, ProfilerCase

logger = logging.getLogger("rocm.test")


@dataclass
class CaseContext:
    """Per-test state; ``run`` applies the case's stall limit to every command."""

    case: ProfilerCase
    node: ProfilerNode
    work: str
    src: str
    binaries: dict[str, str]
    test_item: object | None = None  # the pytest item: the runner adds the known defects that did not reproduce to it
    torch_python: str | None = None
    hw_loader: Callable[[], dict] | None = None
    idle_before: dict = field(default_factory=dict)
    _hw: dict | None = field(default=None, repr=False)

    @property
    def rocprofv3(self) -> str:
        return self.node.rocprofv3

    def path(self, *parts: str) -> str:
        return posixpath.join(self.work, *parts)

    def facts(self) -> dict:
        return self.node.facts()

    def hw(self) -> dict:
        if self._hw is None:
            if self.hw_loader is None:
                raise RuntimeError("no hardware profile loader")
            self._hw = self.hw_loader()
        return self._hw

    def run(self, argv: Sequence[str], *, cwd: str, timeout: float, **kw) -> RunResult:
        kw.setdefault("stall", self.case.stall)
        return self.node.run(argv, cwd=cwd, timeout=timeout, **kw)

    def sh(self, command: str, timeout: float = 300.0):
        return self.node.sh(command, timeout=timeout)

    @property
    def keep_outputs(self) -> bool:
        return os.environ.get(KEEP_OUTPUTS_ENV) == "1"

    def rm(self, *paths: str) -> None:
        """Remove bulky outputs on the node (kept with ROCM_TEST_PROFILER_KEEP_OUTPUTS=1)."""
        if paths and not self.keep_outputs:
            q = join(paths)
            self.node.sh(f"chmod -R u+rwX {q} 2>/dev/null; rm -rf {q}")

    def tool(self, script: str, *args: str, timeout: float = 600.0, label: str | None = None) -> str:
        """Output of a node-side analysis script of src/ (python3 <src>/<script> args...), stripped."""
        rr = self.run(
            [self.node.python, f"{self.src}/{script}", *args],
            cwd=self.work,
            timeout=timeout,
            no_core=False,
            kfd_wait=0.0,
            label=label or script,
        )
        return rr.output.strip()

    def log(self, msg: str) -> None:
        logger.info("[%s] %s", self.case.id, msg)

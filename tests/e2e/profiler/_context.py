# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""What a profiler case gets: the node helper, a fresh work directory, staged sources, built programs.

Node paths: ``work`` (fresh per case), ``src`` (the area's ``src/``: programs' sources and node-side Python tools),
``staged[<dir>]`` (a sub-area's directories listed in ``SubArea.stage``), ``binaries[<program>]`` (the case's built
programs, required and optional), ``build_dir`` (the shared build directory, when the case has programs).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import logging
import os
import posixpath
from typing import TYPE_CHECKING

from tests.common.profiler.command import join
from tests.common.profiler.node import ProfilerNode, RunResult
from tests.e2e.profiler._constants import KEEP_OUTPUTS_ENV, ProfilerCase

if TYPE_CHECKING:
    from tests.e2e.profiler._subarea import SubArea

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
    subarea: SubArea | None = None
    staged: dict[str, str] = field(default_factory=dict)
    build_dir: str | None = None
    _hw: dict | None = field(default=None, repr=False)
    _skipped: dict[str, str] | None = field(default=None, repr=False)

    @property
    def rocprofv3(self) -> str:
        return self.node.rocprofv3

    def path(self, *parts: str) -> str:
        return posixpath.join(self.work, *parts)

    def staged_path(self, stage: str, *parts: str) -> str:
        """Node path inside a staged sub-area directory (``SubArea.stage``)."""
        if stage not in self.staged:
            raise KeyError(f"{stage!r} is not staged (SubArea.stage = {tuple(self.staged)})")
        return posixpath.join(self.staged[stage], *parts)

    def program_skip_reason(self, program: str) -> str:
        """Why the shared build left *program* out (its skipped_programs.txt line), or why it is missing otherwise."""
        if self._skipped is None:
            self._skipped = {}
            if self.build_dir:
                r = self.node.sh(f"cat {join([posixpath.join(self.build_dir, 'skipped_programs.txt')])}")
                for line in (r.stdout if r.ok else "").splitlines():
                    name, sep, reason = line.partition(": ")
                    if sep:
                        self._skipped[name.strip()] = reason.strip()
        if program in self._skipped:
            return f"{program} not built: {self._skipped[program]}"
        if program in self.binaries:
            return ""
        return f"{program} not built (its compilation failed or the case does not list it; see the build log)"

    def optional_program(self, program: str) -> str | None:
        """Node path of an optional program (``case.optional``), or None when this build has none."""
        return self.binaries.get(program)

    def facts(self) -> dict:
        return self.node.facts()

    def hw(self) -> dict:
        if self._hw is None:
            if self.hw_loader is None:
                raise RuntimeError("no hardware profile loader")
            self._hw = self.hw_loader()
        return self._hw

    def run(self, argv: Sequence[str], *, cwd: str, timeout: float, **kw) -> RunResult:
        """ProfilerNode.run with the case's stall limit (a stalled run returns with ``stalled`` set; see
        ``claim_stall``)."""
        kw.setdefault("stall", self.case.stall)
        return self.node.run(argv, cwd=cwd, timeout=timeout, **kw)

    def claim_stall(self, run: RunResult) -> None:
        """The case judged this run's stall itself: the runner adds no HUNG finding for it."""
        self.node.claim_stall(run)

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

    def tool(
        self, script: str, *args: str, timeout: float = 600.0, label: str | None = None, base: str | None = None
    ) -> str:
        """Output of a node-side Python script (python3 <base>/<script> args...), stripped; *base* defaults to src/
        (a sub-area passes ``ctx.staged["<dir>"]`` for its own scripts)."""
        rr = self.run(
            [self.node.python, f"{base or self.src}/{script}", *args],
            cwd=self.work,
            timeout=timeout,
            no_core=False,
            kfd_wait=0.0,
            label=label or script,
        )
        return rr.output.strip()

    def log(self, msg: str) -> None:
        logger.info("[%s] %s", self.case.id, msg)

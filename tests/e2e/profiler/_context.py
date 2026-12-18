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
import re
from typing import TYPE_CHECKING

from tests.common.profiler.command import join
from tests.common.profiler.node import ProfilerNode, RunResult
from tests.common.profiler.verdict import BLOCKED, INFRA_ERROR, UNSUPPORTED, Verdict
from tests.e2e.profiler._constants import KEEP_OUTPUTS_ENV, ProfilerCase

if TYPE_CHECKING:
    from tests.e2e.profiler._subarea import SubArea

logger = logging.getLogger("rocm.test")

MISSING_LEFT_OUT = "left_out"
MISSING_BUILD_FAILED = "build_failed"
MISSING_NOT_LISTED = "not_listed"
MISSING_PREFIX = {
    MISSING_LEFT_OUT: "not built: ",
    MISSING_BUILD_FAILED: "failed to build (CMake builds it on this node; see the build log)",
    MISSING_NOT_LISTED: "not available to this case (not in its binaries or optional programs)",
}


def left_out_status(reason: str) -> str:
    """The verdict of a program CMake left out (its skipped_programs.txt reason), by the verdict module's missing-tool
    rule: a missing node tool (MPI) is BLOCKED; a component only some ROCm builds or newer releases ship (hipFile, the
    rocSHMEM demo source of the SDK's tests) is UNSUPPORTED; anything else the ROCm build under test should have (its
    libraries' CMake packages, its C compiler) is INFRA_ERROR."""
    if re.search(r"\bno MPI\b", reason):
        return BLOCKED
    if re.search(r"hipFile|demo source", reason):
        return UNSUPPORTED
    return INFRA_ERROR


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
    session_probe: dict = field(default_factory=dict)  # the session's basic-GPU probe (conftest, _session_probe)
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

    def program_missing(self, program: str) -> tuple[str, str] | None:
        """None when *program* was built, else ``(kind, reason)``; *kind* is ``MISSING_LEFT_OUT`` (CMake left it out:
        its skipped_programs.txt line, e.g. a missing library), ``MISSING_BUILD_FAILED`` (CMake meant to build it and
        it is not there: its compilation failed) or ``MISSING_NOT_LISTED`` (the case lists it in neither ``binaries``
        nor ``optional``). The reason starts with the kind's ``MISSING_PREFIX`` text after the program name."""
        if self._skipped is None:
            self._skipped = {}
            if self.build_dir:
                r = self.node.sh(f"cat {join([posixpath.join(self.build_dir, 'skipped_programs.txt')])}")
                for line in (r.stdout if r.ok else "").splitlines():
                    name, sep, reason = line.partition(": ")
                    if sep:
                        self._skipped[name.strip()] = reason.strip()
        if program in self._skipped:
            return MISSING_LEFT_OUT, f"{program} {MISSING_PREFIX[MISSING_LEFT_OUT]}{self._skipped[program]}"
        if program in self.binaries:
            return None
        if program not in (*self.case.binaries, *self.case.optional):
            return MISSING_NOT_LISTED, f"{program} {MISSING_PREFIX[MISSING_NOT_LISTED]}"
        return MISSING_BUILD_FAILED, f"{program} {MISSING_PREFIX[MISSING_BUILD_FAILED]}"

    def program_skip_reason(self, program: str) -> str:
        """The reason of ``program_missing`` ("" when *program* was built). Only a ``<program> not built: `` reason
        (CMake left it out) is a platform gap; use ``missing_optional`` to turn it into a verdict."""
        m = self.program_missing(program)
        return m[1] if m else ""

    def missing_optional(self, program: str) -> Verdict | None:
        """None when *program* was built; when CMake left it out (skipped_programs.txt) the verdict of the missing-tool
        rule (``left_out_status``); INFRA_ERROR when it failed to compile or the case does not list it (a broken build
        is not a platform gap)."""
        m = self.program_missing(program)
        if m is None:
            return None
        return Verdict(left_out_status(m[1]) if m[0] == MISSING_LEFT_OUT else INFRA_ERROR, reason=m[1])

    def optional_program(self, program: str) -> str | None:
        """Node path of an optional program (``case.optional``), or None when this build has none (see
        ``missing_optional`` for the verdict)."""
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

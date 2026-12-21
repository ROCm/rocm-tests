# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Sub-areas of tests/e2e/profiler: a directory ``tests/e2e/profiler/<sub>/`` with its own cases on the shared fixtures.

A sub-area's ``conftest.py`` overrides the ``profiler_subarea`` fixture with a :class:`SubArea`; the parent fixtures
(``risky_gate``, ``profiler_ctx``) and :func:`tests.e2e.profiler._runner.run_case` then

- import each case's ``module`` from the sub-area's package (``<package>.<case.module>``),
- judge its verdict against the parent's known defects plus the sub-area's own (keys must not collide); the case's
  expected keys (for the "known defect not reproduced" line) leave out the condition-only keys (``conditional_known``),
  and its ``intermittent_known`` keys join the area's (logged, not listed, when a run does not hit them),
- stage the sub-area directories listed in ``stage`` on the node (``ctx.staged[<dir>]``),
- forward the sub-area's ``forward_env`` variables from the controller to every node command,
- take ``case.binaries`` / ``case.optional`` from the sub-area's own CMake project first (when it has ``cmake``), then
  from the shared programs of ``tests/e2e/profiler/src``.

See ``tests/e2e/profiler/README.md`` for a complete example.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import importlib
import pathlib
import posixpath
import re
import types

import pytest

from tests.common.profiler.command import join
from tests.e2e.profiler._constants import CONDITIONAL_KNOWN, INTERMITTENT_KNOWN, KNOWN_DEFECTS, ProfilerCase

AREA_PACKAGE = "tests.e2e.profiler"


def package_of(directory: str | pathlib.Path) -> str:
    """Dotted package of *directory*: its name and every parent's that has an ``__init__.py``."""
    d = pathlib.Path(directory).resolve()
    parts: list[str] = []
    while (d / "__init__.py").is_file():
        parts.insert(0, d.name)
        d = d.parent
    if not parts:
        raise ValueError(f"{directory} is not a package (no __init__.py)")
    return ".".join(parts)


@dataclass(frozen=True)
class SubArea:
    """One sub-area: its package, known defects, node-side directories, forwarded variables, optional CMake project."""

    name: str
    package: str
    directory: pathlib.Path
    known_defects: Mapping[str, str] = field(default_factory=dict)
    conditional_known: tuple[str, ...] = ()  # own keys that tag a failure only under a node condition
    intermittent_known: tuple[str, ...] = ()  # own or area keys of races a run can simply not hit
    stage: tuple[str, ...] = ()
    forward_env: tuple[str, ...] = ()
    cmake: str | None = None  # sub-directory with the sub-area's own CMakeLists.txt (programs of this layer only)
    cmake_artifact: str | None = None  # one program of that project, the build's cache sentinel

    def __post_init__(self) -> None:
        clash = sorted(k for k, v in self.known_defects.items() if k in KNOWN_DEFECTS and KNOWN_DEFECTS[k] != v)
        if clash:
            raise ValueError(f"sub-area {self.name}: known-defect keys already used by the area: {clash}")
        undefined = sorted(k for k in self.conditional_known if k not in self.known_defects)
        if undefined:
            raise ValueError(f"sub-area {self.name}: conditional keys not in its known defects: {undefined}")
        undefined = sorted(k for k in self.intermittent_known if k not in self.known())
        if undefined:
            raise ValueError(f"sub-area {self.name}: intermittent keys not in the known defects: {undefined}")
        for d in (*self.stage, *((self.cmake,) if self.cmake else ())):
            if not (self.directory / d).is_dir():
                raise ValueError(f"sub-area {self.name}: {self.directory / d} is not a directory")
        if self.cmake and not self.cmake_artifact:
            raise ValueError(f"sub-area {self.name}: cmake needs cmake_artifact (one program it always builds)")

    @classmethod
    def here(
        cls,
        conftest_file: str,
        *,
        known_defects: Mapping[str, str] | None = None,
        conditional_known: tuple[str, ...] = (),
        intermittent_known: tuple[str, ...] = (),
        stage: tuple[str, ...] = (),
        forward_env: tuple[str, ...] = (),
        cmake: str | None = None,
        cmake_artifact: str | None = None,
    ) -> SubArea:
        """The sub-area whose ``conftest.py`` is *conftest_file* (pass ``__file__``)."""
        directory = pathlib.Path(conftest_file).resolve().parent
        return cls(
            name=directory.name,
            package=package_of(directory),
            directory=directory,
            known_defects=dict(known_defects or {}),
            conditional_known=tuple(conditional_known),
            intermittent_known=tuple(intermittent_known),
            stage=tuple(stage),
            forward_env=tuple(forward_env),
            cmake=cmake,
            cmake_artifact=cmake_artifact,
        )

    def known(self) -> dict[str, str]:
        """Known defects the sub-area's verdicts are judged against: the area's plus its own."""
        return {**KNOWN_DEFECTS, **self.known_defects}

    def conditional(self) -> frozenset[str]:
        """Keys left out of a case's derived expected keys: the area's condition-only keys plus the sub-area's."""
        return CONDITIONAL_KNOWN | set(self.conditional_known)

    def intermittent(self) -> frozenset[str]:
        """Keys of races a run can simply not hit: the area's plus the sub-area's."""
        return INTERMITTENT_KNOWN | set(self.intermittent_known)

    def cmake_src(self, repo_root: str | pathlib.Path) -> str:
        """Repository-relative path of the sub-area's CMake project (the form the build fixture expects)."""
        assert self.cmake
        return (self.directory / self.cmake).relative_to(pathlib.Path(repo_root).resolve()).as_posix()


_PROGRAM_RE = re.compile(
    r"^\s*(?:profiler_test_program|profiler_openmp_program|add_executable|add_library|profiler_code_object)"
    r"\(\s*([A-Za-z0-9_.-]+)(\s+SHARED)?",
    re.M,
)


def cmake_programs(cmake_dir: str | pathlib.Path) -> set[str]:
    """File names of the programs a CMakeLists.txt can build (``x``, ``libx.so`` for shared libraries, ``x.hsaco`` for
    code objects), optional ones included; for offline checks that a case table names only existing programs."""
    names = set()
    for m in _PROGRAM_RE.finditer((pathlib.Path(cmake_dir) / "CMakeLists.txt").read_text()):
        name, shared = m.group(1), m.group(2)
        if m.group(0).lstrip().startswith("profiler_code_object"):
            names.add(f"{name}.hsaco")
        elif shared:
            names.add(f"lib{name}.so")
        else:
            names.add(name)
    return names


def shared_programs() -> set[str]:
    """Programs of the shared build (``tests/e2e/profiler/src``)."""
    return cmake_programs(pathlib.Path(__file__).resolve().parent / "src")


BUILD_FINGERPRINT = ".cmake_fingerprint"  # the framework's build cache key file in the build directory


def forget_partial_build(build_dir: str, programs: Iterable[str], sh: Callable[[str], object]) -> list[str]:
    """Programs of *programs* missing from *build_dir* that CMake did not leave out (not in skipped_programs.txt):
    their compilation failed in a build that tolerates failures. When there are any, removes the build's fingerprint
    so the next session rebuilds instead of reusing the partial build as current. *sh* runs a node command and returns
    an object with ``ok`` and ``stdout``."""
    names = sorted(programs)
    if not names:
        return []
    d = join([build_dir])
    r = sh(f"cat {d}/skipped_programs.txt 2>/dev/null")
    skipped = {ln.partition(":")[0].strip() for ln in (getattr(r, "stdout", "") or "").splitlines()}
    r = sh(f'cd {d} && for p in {join(names)}; do test -e "$p" || printf \'%s\\n\' "$p"; done')
    if not getattr(r, "ok", False):
        return []
    missing = [p for p in (getattr(r, "stdout", "") or "").split() if p not in skipped]
    if missing:
        sh(f"rm -f {d}/{BUILD_FINGERPRINT}")
    return missing


def find_programs(names: Iterable[str], builds: Sequence[str], exists: Callable[[str], bool]) -> dict[str, str]:
    """{program: node path} of every program in *names* found in *builds* (first build that has it wins)."""
    found: dict[str, str] = {}
    for b in names:
        for d in builds:
            path = posixpath.join(d, b)
            if exists(path):
                found[b] = path
                break
    return found


def case_module(case: ProfilerCase, subarea: SubArea | None) -> types.ModuleType:
    """The module that implements *case* (``run(ctx) -> Verdict``)."""
    return importlib.import_module(f"{subarea.package if subarea else AREA_PACKAGE}.{case.module}")


def known_defects(subarea: SubArea | None) -> dict[str, str]:
    return subarea.known() if subarea else dict(KNOWN_DEFECTS)


def conditional_known(subarea: SubArea | None) -> frozenset[str]:
    return subarea.conditional() if subarea else CONDITIONAL_KNOWN


def intermittent_known(subarea: SubArea | None) -> frozenset[str]:
    return subarea.intermittent() if subarea else INTERMITTENT_KNOWN


def case_param(case: ProfilerCase):
    """``pytest.param`` of one case with its markers: runtime, multi-GPU, ci.nightly, gpu_state.mutating."""
    marks = [getattr(pytest.mark.runtime, case.runtime)]
    if case.gpus != 1:
        marks += [pytest.mark.hw.multi_gpu, pytest.mark.gpu_count(case.gpus)]
    if case.ci == "nightly":
        marks.append(pytest.mark.ci.nightly)
    if case.risky:
        marks.append(pytest.mark.gpu_state.mutating)
    return pytest.param(case, id=case.id, marks=marks)


def case_params(cases, *, torch: bool | None = None) -> list:
    """``case_param`` of every case (only the PyTorch or only the other cases when *torch* is given)."""
    return [case_param(c) for c in cases if torch is None or c.torch == torch]

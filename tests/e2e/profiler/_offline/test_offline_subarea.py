# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Offline checks of the profiler area's sub-area plumbing (tests/e2e/profiler/_subarea.py, _context.py, _runner.py)
and of the shared program list (tests/e2e/profiler/src/CMakeLists.txt). No GPU required."""

from __future__ import annotations

import dataclasses
import pathlib
import re
import subprocess
import sys
from types import SimpleNamespace

import pytest

from framework.common.helpers import ExecutionResult
from tests.common.profiler.verdict import (
    FAIL,
    INFRA_ERROR,
    NOT_REPRODUCED_PROPERTY,
    PASS,
    Finding,
    Verdict,
)
from tests.e2e.profiler import _runner
from tests.e2e.profiler._constants import CASES, CONDITIONAL_KNOWN, KNOWN_DEFECTS, ProfilerCase
from tests.e2e.profiler._context import (
    MISSING_BUILD_FAILED,
    MISSING_LEFT_OUT,
    MISSING_NOT_LISTED,
    CaseContext,
)
from tests.e2e.profiler._subarea import (
    BUILD_FINGERPRINT,
    SubArea,
    case_module,
    case_param,
    case_params,
    cmake_programs,
    conditional_known,
    find_programs,
    forget_partial_build,
    known_defects,
    package_of,
    shared_programs,
)

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.debug_stack,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

AREA = pathlib.Path(__file__).resolve().parents[1]


def _subarea_tree(root: pathlib.Path, pkg: str = "rpo_fake_pkg", sub: str = "fake_sub", stage=("drivers",)):
    """root/<pkg>/<sub>/ as packages, with conftest.py, the staged directories and a case module."""
    d = root / pkg / sub
    d.mkdir(parents=True)
    (root / pkg / "__init__.py").write_text("")
    (d / "__init__.py").write_text("")
    (d / "conftest.py").write_text("")
    for s in stage:
        (d / s).mkdir()
    (d / "_case_fake.py").write_text(
        "from tests.common.profiler.verdict import Verdict\n"
        "RESULT = {}\n"
        "def run(ctx):\n"
        "    return RESULT['v']\n"
    )
    return d


def test_package_of_area_and_non_package(tmp_path):
    assert package_of(AREA) == "tests.e2e.profiler"
    with pytest.raises(ValueError, match="not a package"):
        package_of(tmp_path)


def test_subarea_here_resolves_name_package_and_stage(tmp_path):
    d = _subarea_tree(tmp_path)
    sub = SubArea.here(str(d / "conftest.py"), stage=("drivers",), forward_env=("X_VAR",))
    assert (sub.name, sub.package, sub.directory) == ("fake_sub", "rpo_fake_pkg.fake_sub", d.resolve())
    assert sub.stage == ("drivers",)
    assert sub.forward_env == ("X_VAR",)
    with pytest.raises(ValueError, match="not a directory"):
        SubArea.here(str(d / "conftest.py"), stage=("missing",))


def test_subarea_known_defects_merge_and_clash(tmp_path):
    d = _subarea_tree(tmp_path)
    key = next(iter(KNOWN_DEFECTS))
    sub = SubArea.here(str(d / "conftest.py"), known_defects={"sub_only": "a sub-area defect", key: KNOWN_DEFECTS[key]})
    assert sub.known()["sub_only"] == "a sub-area defect"
    assert set(KNOWN_DEFECTS) <= set(sub.known())
    assert known_defects(sub) == sub.known()
    assert known_defects(None) == KNOWN_DEFECTS
    with pytest.raises(ValueError, match="already used"):
        SubArea.here(str(d / "conftest.py"), known_defects={key: "a different text"})


def test_subarea_cmake_needs_artifact_and_gives_repo_relative_path(tmp_path):
    d = _subarea_tree(tmp_path, stage=("src",))
    with pytest.raises(ValueError, match="cmake_artifact"):
        SubArea.here(str(d / "conftest.py"), cmake="src")
    sub = SubArea.here(str(d / "conftest.py"), cmake="src", cmake_artifact="prog")
    assert sub.cmake_src(tmp_path) == "rpo_fake_pkg/fake_sub/src"


def test_case_module_from_area_and_from_subarea(tmp_path, monkeypatch):
    area_case = next(c for c in CASES if c.module == "_case_avail_sq_waves_description")
    assert case_module(area_case, None).__name__ == "tests.e2e.profiler._case_avail_sq_waves_description"
    d = _subarea_tree(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    sub = SubArea.here(str(d / "conftest.py"), stage=("drivers",))
    case = ProfilerCase("rpo_999_fake", "_case_fake", "fake")
    try:
        assert case_module(case, sub).__name__ == "rpo_fake_pkg.fake_sub._case_fake"
    finally:
        for m in [m for m in sys.modules if m.startswith("rpo_fake_pkg")]:
            del sys.modules[m]


def test_case_param_markers_match_the_table():
    c = ProfilerCase("rpo_998_x", "_case_x", "x", gpus=2, ci="nightly", runtime="soak", risky=True)
    p = case_param(c)
    names = [m.mark.name for m in p.marks]
    assert p.id == "rpo_998_x"
    assert names == ["runtime.soak", "hw.multi_gpu", "gpu_count", "ci.nightly", "gpu_state.mutating"]
    assert [m.mark.args for m in p.marks if m.mark.name == "gpu_count"] == [(2,)]
    plain = [m.mark.name for m in case_param(ProfilerCase("rpo_997_y", "_case_y", "y")).marks]
    assert plain == ["runtime.medium"]
    assert len(case_params(CASES, torch=True)) == sum(c.torch for c in CASES)
    assert len(case_params(CASES)) == len(CASES)


def test_find_programs_prefers_the_first_build():
    have = {"/sub/a", "/shared/a", "/shared/b"}
    found = find_programs(("a", "b", "c"), ["/sub", "/shared"], have.__contains__)
    assert found == {"a": "/sub/a", "b": "/shared/b"}


def test_shared_programs_cover_every_case_and_every_skip_line():
    progs = shared_programs()
    assert {b for c in CASES for b in (*c.binaries, *c.optional)} <= progs
    text = (AREA / "src" / "CMakeLists.txt").read_text()
    skipped = set(re.findall(r"profiler_skip\(([A-Za-z0-9_.-]+)\s", text))
    assert skipped
    assert skipped <= progs
    for name in ("feat_app", "libdiscard_client.so", "libpreload_probe.so", "k200.hsaco", "unload_wait_module.hsaco"):
        assert name in progs
    for src in [*AREA.joinpath("src").glob("*.c*"), *AREA.joinpath("src").glob("*.hip")]:
        assert src.read_text().startswith("// Copyright Advanced Micro Devices, Inc.\n// SPDX-License-Identifier: MIT")


def test_cmake_programs_parses_each_form(tmp_path):
    (tmp_path / "CMakeLists.txt").write_text(
        "profiler_test_program(alpha alpha.cpp)\n"
        "  add_executable(beta-demo x.cpp)\n"
        "add_library(gamma SHARED g.cpp)\n"
        'profiler_code_object(delta "${S}/d.cpp")\n'
        "profiler_openmp_program(eps e.c)\n"
        "function(f name)\n  add_executable(${name} ${ARGN})\nendfunction()\n"
    )
    assert cmake_programs(tmp_path) == {"alpha", "beta-demo", "libgamma.so", "delta.hsaco", "eps"}


class _FakeNode:
    def __init__(self, files: dict[str, str] | None = None):
        self.files = files or {}
        self.runs: list[list[str]] = []
        self.python = "python3"
        self.kfd_leftovers: list = []
        self.not_started: list = []

    def unhandled_stalls(self) -> list:
        return []

    def sh(self, command: str, timeout: float = 300.0):
        path = command.split(" ", 1)[1].strip("'")
        if command.startswith("cat ") and path in self.files:
            return ExecutionResult(exit_code=0, stdout=self.files[path], stderr="")
        return ExecutionResult(exit_code=1, stdout="", stderr="no such file")

    def run(self, argv, **kw):
        self.runs.append(list(argv))
        return SimpleNamespace(output=" out \n")


def _ctx(node, **kw) -> CaseContext:
    return CaseContext(
        case=ProfilerCase("rpo_996_z", "_case_fake", "z"), node=node, work="/w", src="/s", binaries={}, **kw
    )


def _local_sh(command: str):
    r = subprocess.run(["bash", "-c", command], capture_output=True, text=True, check=False)
    return SimpleNamespace(ok=r.returncode == 0, stdout=r.stdout)


def test_partial_build_drops_the_fingerprint(tmp_path):
    b = tmp_path / "build dir"
    b.mkdir()
    (b / BUILD_FINGERPRINT).write_text('{"structural": "a", "full": "b"}')
    (b / "skipped_programs.txt").write_text("rccl_allreduce: RCCL not found\n")
    for p in ("feat_app", "libdiscard_client.so"):
        (b / p).write_text("")
    # complete build (the left-out program is not a gap): the fingerprint stays
    assert forget_partial_build(str(b), {"feat_app", "libdiscard_client.so", "rccl_allreduce"}, _local_sh) == []
    assert (b / BUILD_FINGERPRINT).exists()
    # a program CMake meant to build is missing: reported, and the next session rebuilds
    missing = forget_partial_build(str(b), {"feat_app", "api_overhead_bench", "rccl_allreduce"}, _local_sh)
    assert missing == ["api_overhead_bench"]
    assert not (b / BUILD_FINGERPRINT).exists()
    assert forget_partial_build(str(b), set(), _local_sh) == []


def test_missing_optional_separates_left_out_from_compile_failure():
    node = _FakeNode({"/b/skipped_programs.txt": "rccl_allreduce: RCCL not found\n"})
    case = ProfilerCase("rpo_996_z", "_case_fake", "z", optional=("rccl_allreduce", "api_overhead_bench", "feat_app"))
    ctx = CaseContext(case=case, node=node, work="/w", src="/s", binaries={"feat_app": "/b/feat_app"}, build_dir="/b")
    assert ctx.missing_optional("feat_app") is None
    assert ctx.program_missing("feat_app") is None
    left = ctx.missing_optional("rccl_allreduce")
    assert left is not None
    assert left.status == INFRA_ERROR  # a library the ROCm build under test should have (the missing-tool rule)
    assert left.reason == "rccl_allreduce not built: RCCL not found"
    assert ctx.program_missing("rccl_allreduce") == (MISSING_LEFT_OUT, left.reason)
    broken = ctx.missing_optional("api_overhead_bench")
    assert broken is not None
    assert broken.status == INFRA_ERROR
    assert broken.reason.startswith("api_overhead_bench failed to build")
    assert ctx.program_missing("api_overhead_bench")[0] == MISSING_BUILD_FAILED
    unlisted = ctx.missing_optional("omp_app")
    assert unlisted is not None
    assert unlisted.status == INFRA_ERROR
    assert ctx.program_missing("omp_app")[0] == MISSING_NOT_LISTED
    # without a build directory nothing is left out by CMake: a listed missing program failed to build
    ctx2 = CaseContext(case=case, node=node, work="/w", src="/s", binaries={})
    assert ctx2.missing_optional("rccl_allreduce").status == INFRA_ERROR


def test_context_program_skip_reason_staged_paths_and_tool_base():
    node = _FakeNode({"/b/skipped_programs.txt": "omp_app: no amdclang\nrccl_allreduce: RCCL not found\n"})
    ctx = _ctx(node, build_dir="/b", staged={"drivers": "/n/drivers"})
    ctx.binaries["feat_app"] = "/b/feat_app"
    assert ctx.program_skip_reason("omp_app") == "omp_app not built: no amdclang"
    assert ctx.program_skip_reason("feat_app") == ""
    assert "not available to this case" in ctx.program_skip_reason("other")
    assert ctx.optional_program("feat_app") == "/b/feat_app"
    assert ctx.optional_program("omp_app") is None
    assert ctx.staged_path("drivers", "x.py") == "/n/drivers/x.py"
    with pytest.raises(KeyError):
        ctx.staged_path("nope")
    assert ctx.tool("t.py", "a") == "out"
    assert node.runs[-1] == ["python3", "/s/t.py", "a"]
    assert ctx.tool("d.py", base=ctx.staged["drivers"]) == "out"
    assert node.runs[-1] == ["python3", "/n/drivers/d.py"]


@pytest.mark.parametrize("with_subarea", [True, False])
def test_run_case_uses_the_subarea_module_and_known_defects(tmp_path, monkeypatch, with_subarea):
    d = _subarea_tree(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(_runner.gpu_idle, "leftovers", lambda *a, **k: [])
    try:
        sub = SubArea.here(str(d / "conftest.py"), known_defects={"fake_known": "a fake known defect"})
        import rpo_fake_pkg.fake_sub._case_fake as fake

        ctx = _ctx(_FakeNode(), subarea=sub)
        fake.RESULT["v"] = Verdict(PASS)
        _runner.run_case(ctx)
        fake.RESULT["v"] = Verdict(FAIL, findings=[Finding("cfg", "check", "detail", "fake_known")])
        if with_subarea:
            with pytest.raises(pytest.xfail.Exception, match="a fake known defect"):
                _runner.run_case(ctx)
        else:
            ctx.subarea = None
            with pytest.raises(ModuleNotFoundError):
                _runner.run_case(ctx)
    finally:
        for m in [m for m in sys.modules if m.startswith("rpo_fake_pkg")]:
            del sys.modules[m]


def test_subarea_conditional_keys_must_be_its_own(tmp_path):
    d = _subarea_tree(tmp_path)
    sub = SubArea.here(str(d / "conftest.py"), known_defects={"c": "x"}, conditional_known=("c",))
    assert sub.conditional() == CONDITIONAL_KNOWN | {"c"}
    assert conditional_known(sub) == sub.conditional()
    assert conditional_known(None) == CONDITIONAL_KNOWN
    with pytest.raises(ValueError, match="conditional keys not in its known defects"):
        SubArea.here(str(d / "conftest.py"), conditional_known=("nope",))


def test_subarea_intermittent_keys_join_the_area_ones(tmp_path):
    from tests.e2e.profiler._constants import INTERMITTENT_KNOWN
    from tests.e2e.profiler._subarea import intermittent_known

    d = _subarea_tree(tmp_path)
    sub = SubArea.here(str(d / "conftest.py"), known_defects={"c": "x"}, intermittent_known=("c",))
    assert intermittent_known(sub) == INTERMITTENT_KNOWN | {"c"}
    assert intermittent_known(None) == INTERMITTENT_KNOWN
    with pytest.raises(ValueError, match="intermittent keys not in the known defects"):
        SubArea.here(str(d / "conftest.py"), intermittent_known=("nope",))


def test_shared_subarea_keys_are_defined_once_by_the_area():
    from tests.e2e.profiler._constants import KNOWN_DEFECTS

    shared = {"summary_output_path", "spm_output_rocpd_only", "ompt_rocpd_only_no_warning", "rocjpeg_rocpd_missing"}
    assert shared | {"att_no_intercept_all_se"} <= set(KNOWN_DEFECTS)


def test_run_case_reports_the_subarea_keys_that_did_not_reproduce(tmp_path, monkeypatch):
    d = _subarea_tree(tmp_path)
    (d / "_case_keys.py").write_text(
        "from tests.common.profiler.verdict import Finding, Verdict\n"
        "RESULT = {}\n"
        "TAGS = ('fake_a', 'fake_b', 'fake_cond', 'not_a_key')\n"
        "def run(ctx):\n"
        "    return RESULT['v']\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(_runner.gpu_idle, "leftovers", lambda *a, **k: [])
    try:
        table = {"fake_a": "defect a", "fake_b": "defect b", "fake_cond": "defect under a node condition"}
        sub = SubArea.here(str(d / "conftest.py"), known_defects=table, conditional_known=("fake_cond",))
        import rpo_fake_pkg.fake_sub._case_keys as keys

        case = ProfilerCase("rpo_995_k", "_case_keys", "k")
        assert _runner.expected_known(case, keys, sub.known(), sub.conditional()) == ("fake_a", "fake_b")
        item = SimpleNamespace(user_properties=[])
        ctx = _ctx(_FakeNode(), subarea=sub, test_item=item)
        ctx.case = case
        keys.RESULT["v"] = Verdict(PASS)
        _runner.run_case(ctx)
        assert item.user_properties == []  # the case did not mark which checks ran
        keys.RESULT["v"] = Verdict(PASS).mark_checked("fake_a", "fake_b")
        _runner.run_case(ctx)
        assert item.user_properties == [(NOT_REPRODUCED_PROPERTY, "fake_a, fake_b")]
        item.user_properties.clear()
        keys.RESULT["v"] = Verdict(FAIL, findings=[Finding("cfg", "check", "detail", "fake_b")]).mark_checked(
            "fake_a", "fake_b"
        )
        with pytest.raises(pytest.xfail.Exception, match="defect b"):
            _runner.run_case(ctx)
        assert item.user_properties == [(NOT_REPRODUCED_PROPERTY, "fake_a")]
        item.user_properties.clear()
        ctx.subarea = dataclasses.replace(sub, intermittent_known=("fake_a",))
        keys.RESULT["v"] = Verdict(PASS).mark_checked("fake_a", "fake_b")
        _runner.run_case(ctx)
        assert item.user_properties == [(NOT_REPRODUCED_PROPERTY, "fake_b")]
        ctx.subarea = sub
        ctx.case = dataclasses.replace(case, known=())
        item.user_properties.clear()
        keys.RESULT["v"] = Verdict(PASS)
        _runner.run_case(ctx)
        assert item.user_properties == []
    finally:
        for m in [m for m in sys.modules if m.startswith("rpo_fake_pkg")]:
            del sys.modules[m]


def test_cases_with_programs_skip_without_the_build_tools():
    """The missing-tool rule: a missing part of the --rock-dir build (its clang++, HIP's CMake packages) is
    INFRA_ERROR, a missing node tool (cmake) BLOCKED."""
    from tests.e2e.profiler.conftest import missing_build_tools, require_build_tools

    def node(absent):
        return SimpleNamespace(rock_dir="/r", sh=lambda cmd: SimpleNamespace(ok=not any(a in cmd for a in absent)))

    assert missing_build_tools(node(())) == []
    require_build_tools(node(()))
    core = node(("command -v cmake", "lib/cmake/hip/hip-config.cmake"))
    assert missing_build_tools(core) == [
        ("cmake on PATH", False),
        ("HIP's CMake packages (/r/lib/cmake/hip, /r/lib/cmake/hip-lang: the ROCm development package)", True),
    ]
    with pytest.raises(pytest.fail.Exception, match=r"^INFRA_ERROR .*--rock-dir.*: no HIP's CMake packages"):
        require_build_tools(core)
    with pytest.raises(pytest.skip.Exception, match=r"^BLOCKED: node tool missing.*: no cmake on PATH$"):
        require_build_tools(node(("command -v cmake",)))
    assert missing_build_tools(node(("bin/clang++",))) == [("the ROCm clang++", True)]
    with pytest.raises(pytest.fail.Exception, match=r"^INFRA_ERROR .*no the ROCm clang\+\+"):
        require_build_tools(node(("bin/clang++",)))


@pytest.mark.parametrize(
    ("reason", "status"),
    [
        ("no MPI (C++) found", "BLOCKED"),
        ("hipFile (include/hipfile.h, libhipfile) not in this ROCm", "UNSUPPORTED"),
        (
            "the rocSHMEM demo source share/rocprofiler-sdk/tests/bin/rocshmem/rocshmem.cpp is not in this ROCm",
            "UNSUPPORTED",
        ),
        ("rocSOLVER or rocBLAS not found in this ROCm", "INFRA_ERROR"),
        ("RCCL not found in this ROCm", "INFRA_ERROR"),
        ("the ROCm C compiler lib/llvm/bin/amdclang was not found", "INFRA_ERROR"),
    ],
)
def test_left_out_programs_follow_the_missing_tool_rule(reason, status):
    from tests.e2e.profiler._context import left_out_status

    assert left_out_status(reason) == status


def test_session_probe_rule():
    """The session's basic-GPU probe: non-success calls counted from hip_mem_probe's output, a run failed unless it
    exits 0 with every call successful."""
    from tests.e2e.profiler import _session_probe as sp

    assert sp.non_success("hipMalloc=hipSuccess\nname=gfx942\nhipMemset=hipErrorOutOfMemory\nfree=1\n") == 1
    ok = {"rc": 0, "errors": 0}
    assert sp.failed({"default": ok, "devq0": ok}) == []
    assert sp.failed({"default": ok, "devq0": {"rc": 0, "errors": 2}}) == ["devq0"]
    assert sp.failed({"default": {"rc": 139, "errors": 0}}) == ["default", "devq0"]

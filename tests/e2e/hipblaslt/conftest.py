# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
conftest.py -- Build fixtures for tests/e2e/hipblaslt/.

Binary registry
---------------
This area mixes two build strategies:

1. ``compile_binary`` (hipcc direct) for pure C++ binaries:

2. CMake build for the ``.hip`` source that requires HIP language mode:
   - ``hipblaslt_heuristic_workspace`` (binary: ``hipblaslt-heuristic-test``)

CompileSpec pattern
-------------------
Each C++ binary is declared in ``_SPECS`` as a ``CompileSpec`` entry.
Adding a new binary is two steps:

    1. Add one ``CompileSpec`` entry to ``_SPECS``.
    2. Add one ``@pytest.fixture(scope="session")`` that calls ``_build()``.

All per-binary compile options (std, opt, arch, flags, include_dirs) live in
``_SPECS`` — never scattered across test files.

CMake pattern (hipblaslt_heuristic_workspace)
---------------------------------------------
The ``.hip`` source requires the HIP language property (``set_source_files_properties``),
which is not available through direct hipcc invocation.  The ``_hip_heuristic_cmake_build_dir``
fixture runs ``cmake -S ... -B ...`` followed by ``cmake --build``, the same pattern
as ``hwq_heuristic`` conftest.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
import pathlib
import re
import shlex
import shutil
import subprocess

import pytest

logger = logging.getLogger(__name__)

_SUBDIR = "hipblaslt"
_CMAKE_SRC_DIR = "tests/e2e/hipblaslt/src/hipblaslt_heuristic_workspace"
_CMAKE_BINARY_NAME = "hipblaslt-heuristic-test"
# The Windows build produces an .exe; the CMake target name is the same.
_EXE = ".exe" if os.name == "nt" else ""
_CMAKE_BINARY_FILE = _CMAKE_BINARY_NAME + _EXE
_WIN_CPP_SRC_DIR = "tests/e2e/hipblaslt/src/hipblaslt_windows_cpp"
_ZERO_MAT_SRC_DIR = "tests/e2e/hipblaslt/src/hipblaslt_zero_mat"
_ZERO_MAT_BINARY = "hipblaslt_zero_mat"
_HIPBLASLT_TEST_BINARY = "hipblaslt-test" + _EXE
_TENSILE_SELECTION_ENV = "TENSILE_SOLUTION_SELECTION_METHOD"
_GFX_RE = re.compile(r"^gfx[0-9a-z]+", re.MULTILINE)


# ---------------------------------------------------------------------------
# CompileSpec — per-binary compile options
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompileSpec:
    """Compile-time options for a single HIP/C++ binary.

    All source paths are relative to the repo root (where pytest is invoked).
    ``include_dirs`` defaults to an empty list; extend it for binaries that
    need extra headers beyond the system paths.

    Attributes:
        src:          Source file path, relative to repo root.
        output_name:  Binary filename written under ``output/test-binaries/hipblaslt/``.
        std:          C++ standard (default ``"c++17"``).
        opt:          Optimisation flag (default ``"-O2"``).
        arch:         GFX target for ``--offload-arch`` (``None`` = hipcc auto-detect).
        include_dirs: ``-I`` paths.
        flags:        Extra compiler flags as a single string.  Split by
                      ``shlex.split()`` before being forwarded to hipcc.
    """

    src: str
    output_name: str
    std: str = "c++17"
    opt: str = "-O2"
    arch: str | None = None
    include_dirs: list[str] = field(default_factory=list)
    flags: str = ""


def _specs(rock_dir: str) -> dict[str, CompileSpec]:
    """Build the binary registry, substituting ``rock_dir`` into include/link paths.

    Args:
        rock_dir: Resolved ROCm/TheRock install path (from ``rock_dir`` fixture).

    Returns:
        Mapping of output_name → CompileSpec.
    """
    include = f"{rock_dir}/include"
    return {
        "mini_residual_app": CompileSpec(
            src="tests/e2e/hipblaslt/src/mini_residual_app.cpp",
            output_name="mini_residual_app",
            std="c++17",
            opt="-O2",
            include_dirs=[include],
            flags=f"-L{rock_dir}/lib -lhipblaslt",
        ),
        "gemm_heuristic_workspace_budget": CompileSpec(
            src="tests/e2e/hipblaslt/src/gemm_heuristic_workspace_budget.cpp",
            output_name="gemm_heuristic_workspace_budget",
            std="c++17",
            opt="-O2",
            include_dirs=[include],
            flags=f"-L{rock_dir}/lib -lhipblaslt -lhipblas -lamdhip64",
        ),
    }


# ---------------------------------------------------------------------------
# Internal helper — eliminates the repetition in every fixture body.
# ---------------------------------------------------------------------------


def _build(compile_binary, name: str, rock_dir: str) -> str:
    """Look up *name* in the spec registry and delegate to the ``compile_binary`` factory.

    Args:
        compile_binary: Session-scoped factory fixture from ``builder_plugin``.
        name:           Key in the spec registry (equals ``output_name``).
        rock_dir:       Path to the ROCm/TheRock install; forwarded to ``_specs()``.

    Returns:
        Path to the compiled binary.
    """
    specs = _specs(rock_dir)
    spec = specs[name]
    return compile_binary(
        src=spec.src,
        output_name=spec.output_name,
        include_dirs=spec.include_dirs,
        std=spec.std,
        opt=spec.opt,
        arch=spec.arch,
        extra_flags=shlex.split(spec.flags) if spec.flags else None,
        subdir=_SUBDIR,
    )


# ---------------------------------------------------------------------------
# compile_binary fixtures (C++ sources via hipcc)
# ---------------------------------------------------------------------------


def _tree_snapshot(root: pathlib.Path, *, max_depth: int = 3, max_entries: int = 150) -> str:
    """Return an indented tree of *root* up to *max_depth* levels deep.

    Entries are capped at *max_entries* to avoid flooding the failure message.
    Directories that do not exist emit a single ``(not found)`` line.

    Args:
        root:        Directory to walk.
        max_depth:   Maximum recursion depth (1 = direct children only).
        max_entries: Hard cap on total lines emitted.

    Returns:
        Multi-line string ready to embed in a ``pytest.fail`` message.
    """
    if not root.exists():
        return f"  {root}  (not found)"

    lines: list[str] = [f"  {root}/"]
    count = 0
    for entry in sorted(root.rglob("*")):
        depth = len(entry.relative_to(root).parts)
        if depth > max_depth:
            continue
        indent = "    " + "  " * (depth - 1)
        suffix = "/" if entry.is_dir() else ""
        lines.append(f"{indent}{entry.name}{suffix}")
        count += 1
        if count >= max_entries:
            lines.append(f"    ... (truncated at {max_entries} entries)")
            break
    return "\n".join(lines)


def _check_hipblaslt_headers(rock_dir: str) -> None:
    """Fail with actionable message if hipblaslt dev headers are missing.

    hipblaslt/hipblaslt.h must be present under ``{rock_dir}/include/`` for direct
    hipcc compilation.  When absent, the error from hipcc is cryptic; this guard
    surfaces a clear message with searched paths and a directory snapshot of
    ``include/``, ``lib/``, and ``bin/`` so the missing artifact can be identified
    immediately.

    Args:
        rock_dir: Path to the ROCm/TheRock install root.
    """
    hipblaslt_h = pathlib.Path(rock_dir) / "include" / "hipblaslt" / "hipblaslt.h"
    if not hipblaslt_h.exists():
        searched = [
            pathlib.Path(rock_dir) / "include" / "hipblaslt",
            pathlib.Path(rock_dir) / "include",
        ]
        root = pathlib.Path(rock_dir)
        snapshot = "\n\n".join(f"[{name}]\n{_tree_snapshot(root / name)}" for name in ("include", "lib", "bin"))
        pytest.fail(
            "hipblaslt/hipblaslt.h not found. Searched:\n"
            + "\n".join(f"  {p}" for p in searched)
            + "\n\ntherock_build dir snapshot (include / lib / bin):\n"
            + snapshot
            + "\n\nhipBLASLt headers are in blas_lib — verify the --blas artifact was downloaded "
            "and extracted correctly (pass --blas to install_rocm_from_artifacts.py)."
        )


@pytest.fixture(scope="session")
def _hipblaslt_windows_cpp_build_dir(gpu_arch: str | None, cmake_build_dir) -> str:
    """Build the Windows-only hipcc targets for the C++ tests; return the build dir.

    Linux compiles these sources directly with ``compile_binary``. That path is not
    used on Windows, so they are built through the shared hipcc CMake helper instead.
    """
    if not shutil.which("cmake"):
        pytest.fail(
            f"cmake not found in PATH ({os.environ.get('PATH', '')}) — install cmake on the test host "
            "(winget install Kitware.CMake) and make sure it is on PATH."
        )
    return cmake_build_dir(
        src=_WIN_CPP_SRC_DIR,
        subdir="hipblaslt_windows_cpp",
        gpu_arch=gpu_arch,
        compiler_mode="none",
        label="hipblaslt_windows_cpp",
        sync_dirs=[_WIN_CPP_SRC_DIR],
        # Sentinel for the fingerprint check: rebuilds when the compile command or
        # the hipcc under --rock-dir changes, instead of reusing an old build dir.
        artifact="mini_residual_app.exe",
    )


def _windows_cpp_binary(build_dir: str, name: str) -> str:
    """Return the path of *name* built by ``_hipblaslt_windows_cpp_build_dir``."""
    binary = os.path.join(build_dir, name + ".exe")
    assert os.path.isfile(binary), f"{name}: binary not found at {binary} after build"
    return binary


@pytest.fixture(scope="session")
def mini_residual_app_binary(compile_binary, rock_dir: str, cmake_executor, request) -> str:
    """Build mini_residual_app.cpp → binary path.  Used by test_mini_residual_app.py."""
    if os.name == "nt":
        return _windows_cpp_binary(request.getfixturevalue("_hipblaslt_windows_cpp_build_dir"), "mini_residual_app")
    if cmake_executor is None:
        _check_hipblaslt_headers(rock_dir)
    return _build(compile_binary, "mini_residual_app", rock_dir)


@pytest.fixture(scope="session")
def gemm_heuristic_workspace_budget_binary(compile_binary, rock_dir: str, cmake_executor, request) -> str:
    """Build gemm_heuristic_workspace_budget.cpp → binary path.  Used by test_gemm_heuristic_workspace.py."""
    if os.name == "nt":
        return _windows_cpp_binary(
            request.getfixturevalue("_hipblaslt_windows_cpp_build_dir"), "gemm_heuristic_workspace_budget"
        )
    if cmake_executor is None:
        _check_hipblaslt_headers(rock_dir)
    return _build(compile_binary, "gemm_heuristic_workspace_budget", rock_dir)


@pytest.fixture
def hipblaslt_cmd(request, binary_cmd):
    """Return a factory that builds the shell command to run a hipBLASLt test binary.

    ``hipblaslt_cmd(binary, args="", tensile=True)`` wraps the shared ``binary_cmd``
    and, when *tensile* is true, adds ``HIPBLASLT_TENSILE_LIBPATH`` (resolving and
    validating ``tensile_lib_path`` only then). Tests do not repeat it:

    - Linux: ``env LD_LIBRARY_PATH=... [HIPBLASLT_TENSILE_LIBPATH=...] <binary> <args>``
    - Windows (cmd.exe): ``set "PATH=<rock_dir>\\bin;%PATH%" && [set "HIPBLASLT_TENSILE_LIBPATH=..." &&]``
      ``"<binary>" <args>``
    """

    def _make(binary: str, args: str = "", *, tensile: bool = True) -> str:
        env = {"HIPBLASLT_TENSILE_LIBPATH": request.getfixturevalue("tensile_lib_path")} if tensile else None
        return binary_cmd(binary, args, env=env)

    return _make


# ---------------------------------------------------------------------------
# CMake fixture for the .hip source (hipblaslt_heuristic_workspace)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def _hip_heuristic_cmake_build_dir(hipblaslt_heuristic_gpu_arch: str | None, cmake_build_dir, cmake_executor) -> str:
    """Build hipblaslt-heuristic-test via CMake; return build directory path.

    Runs ``cmake -S <src> -B <build> -DROCM_PATH=<rock_dir> [-DGPU_ARCH=<arch>]``
    followed by ``cmake --build <build> --parallel``.  Both steps raise
    ``AssertionError`` on failure so pytest reports them as ``ERROR`` on every
    test that depends on this fixture.

    In ``--remote-node`` mode, cmake runs on the remote host via ``cmake_executor``
    (an ``SshExecutor``).  In local mode, cmake must be present in ``PATH``; the
    fixture fails setup when it is absent rather than raising ``FileNotFoundError``.

    Args:
        hipblaslt_heuristic_gpu_arch: ``--gpu-arch``, else the detected arch of GPU 0.
        cmake_build_dir:     Session-scoped CMake build factory from ``builder_plugin``.
        cmake_executor:      Session-scoped ``SshExecutor`` for remote cmake; ``None`` for local builds.

    Returns:
        Absolute path to the CMake build directory containing the binary.
    """
    if cmake_executor is None and not shutil.which("cmake"):
        pytest.fail(
            f"cmake not found in PATH ({os.environ.get('PATH', '')}) — install cmake on the test host "
            f"to build {_CMAKE_BINARY_NAME}"
        )

    return cmake_build_dir(
        src=_CMAKE_SRC_DIR,
        subdir="hipblaslt_heuristic_workspace",
        gpu_arch=hipblaslt_heuristic_gpu_arch,
        compiler_mode="optional_auto",
        label="hipblaslt_heuristic_workspace",
        sync_dirs=[_CMAKE_SRC_DIR],
        artifact=_CMAKE_BINARY_FILE,
        target=_CMAKE_BINARY_NAME,
    )


@pytest.fixture(scope="session")
def tensile_lib_path(rock_dir: str, gpu_arch: str | None, arch_lib_path, cmake_executor) -> str:
    """Resolve and validate the hipBLASLt Tensile library directory path.

    Constructs the per-arch Tensile kernel directory path and validates that a
    lazy master library ``TensileLibrary_lazy_<arch>.dat`` is present — in either
    the plain form or one of the compressed forms TheRock now ships
    (``.dat.zlib`` / ``.dat.gz``). hipBLASLt/Tensile loads the compressed library
    directly at runtime, so any of these variants means the kernels are installed
    and usable; only the *absence of all* variants is a real failure.

    - **Local mode** (``cmake_executor is None``): uses ``pathlib.Path.exists()``
      — fast and requires no subprocess.
    - **Remote-node mode**: runs ``test -f <path>`` via ``cmake_executor`` so the
      check executes on the host where the ROCm stack is actually installed,
      not on the pytest coordinator.

    When ``gpu_arch`` is ``None`` the base library directory is returned without
    validation (runtime auto-detection fallback — may fail if files only exist
    under an arch sub-directory).

    Args:
        rock_dir:       Resolved ROCm/TheRock install path.
        gpu_arch:       Target GPU architecture string (e.g. ``"gfx90a"``), or ``None``.
        arch_lib_path:  Session callable that appends ``/<arch>`` to a base path.
        cmake_executor: Session-scoped ``SshExecutor`` when ``--remote-node`` is
                        active; ``None`` in local mode.

    Returns:
        Absolute path string to the resolved Tensile library directory.
    """
    return _checked_tensile_lib(arch_lib_path(_tensile_library_base(rock_dir)), gpu_arch, cmake_executor)


@pytest.fixture(scope="session")
def hipblaslt_heuristic_tensile_lib_path(
    rock_dir: str, hipblaslt_heuristic_gpu_arch: str | None, cmake_executor
) -> str:
    """Same as ``tensile_lib_path``, for the arch from ``hipblaslt_heuristic_gpu_arch``."""
    base = _tensile_library_base(rock_dir)
    arch = hipblaslt_heuristic_gpu_arch
    return _checked_tensile_lib(str(base / arch) if arch else str(base), arch, cmake_executor)


def _tensile_library_base(rock_dir: str) -> pathlib.Path:
    """Return the hipBLASLt Tensile library base directory under *rock_dir*."""
    # Linux installs keep the kernels under lib/; Windows installs keep them under bin/.
    library_dir = ("bin", "hipblaslt", "library") if os.name == "nt" else ("lib", "hipblaslt", "library")
    return pathlib.Path(rock_dir).joinpath(*library_dir)


def _checked_tensile_lib(tensile_lib: str, gpu_arch: str | None, cmake_executor) -> str:
    """Return *tensile_lib*, failing when *gpu_arch* is set and its lazy library is absent."""
    if gpu_arch:
        stem = f"{tensile_lib}/TensileLibrary_lazy_{gpu_arch}.dat"
        # TheRock ships the lazy library either uncompressed or zlib/gzip-compressed;
        # hipBLASLt decompresses on load, so accept whichever variant is present.
        candidates = [stem, f"{stem}.zlib", f"{stem}.gz"]
        if not _any_tensile_lib_present(candidates, cmake_executor):
            checked = "\n".join(f"  - {path}" for path in candidates)
            pytest.fail(
                f"hipBLASLt Tensile kernels missing for arch {gpu_arch!r}. Checked (plain + compressed):\n"
                f"{checked}\n"
                "Install the BLAS artifact package (pass --blas to install_rocm_from_artifacts.py)."
            )

    return tensile_lib


def _any_tensile_lib_present(candidates: list[str], cmake_executor) -> bool:
    """Return True if any candidate lazy-library file exists (local or remote).

    Args:
        candidates:     Absolute paths to accept (plain and compressed variants).
        cmake_executor: ``SshExecutor`` for remote checks, or ``None`` for local.

    Returns:
        True as soon as one candidate is found.
    """
    if cmake_executor is None:
        return any(pathlib.Path(path).exists() for path in candidates)

    # Single round-trip: `test -f a || test -f b || ...`.
    expr = " || ".join(f"test -f {shlex.quote(path)}" for path in candidates)
    return cmake_executor.run(expr).ok


@pytest.fixture(scope="session")
def hipblaslt_heuristic_gpu_arch(gpu_arch: str | None, rock_dir: str, cmake_executor) -> str | None:
    """Return ``--gpu-arch``, else the arch of GPU 0 from ``offload-arch``; ``None`` if no GPU is found.

    Fails if ``offload-arch`` is in neither ``lib/llvm/bin`` (TheRock) nor ``llvm/bin`` (classic ROCm).
    """
    if gpu_arch:
        return gpu_arch
    name = "offload-arch" + (".exe" if os.name == "nt" else "")
    candidates = [os.path.join(rock_dir, *parts, name) for parts in (("lib", "llvm", "bin"), ("llvm", "bin"))]
    if cmake_executor is None:
        tool = next((path for path in candidates if os.path.isfile(path)), None)
    else:
        tool = next((path for path in candidates if cmake_executor.run(f"test -x {shlex.quote(path)}").ok), None)
    if tool is None:
        pytest.fail(f"offload-arch not found (tried {', '.join(candidates)}); pass --gpu-arch or fix --rock-dir")
    if cmake_executor is None:
        try:
            out = subprocess.run([tool], capture_output=True, text=True, timeout=120, check=False).stdout
        except (OSError, subprocess.TimeoutExpired):
            out = ""
    else:
        out = cmake_executor.run(shlex.quote(tool)).stdout or ""
    found = _GFX_RE.search(out)
    return found.group(0) if found else None


@pytest.fixture(scope="session")
def hipblaslt_heuristic_workspace_supported(hipblaslt_heuristic_gpu_arch: str | None) -> None:
    """Skip the heuristic workspace test off MI3xx (gfx942, gfx950) and MI45x (gfx1250).

    Request it before the build and Tensile fixtures so an unsupported GPU skips
    without building.
    """
    arch = (hipblaslt_heuristic_gpu_arch or "").split(":", 1)[0]
    if arch not in ("gfx942", "gfx950") and not arch.startswith("gfx1250"):
        pytest.skip(
            f"hipBLASLt heuristic workspace test runs only on gfx942, gfx950 and gfx1250, not {arch or 'no GPU'}"
        )


@pytest.fixture(scope="session")
def hipblaslt_heuristic_workspace_binary(_hip_heuristic_cmake_build_dir: str, cmake_executor) -> str:
    """Return absolute path to the compiled hipblaslt-heuristic-test binary.

    Args:
        _hip_heuristic_cmake_build_dir: Build directory from the shared CMake fixture.
        cmake_executor:                 ``SshExecutor`` when running remotely, ``None`` for local.

    Returns:
        Absolute path to the ``hipblaslt-heuristic-test`` binary.
    """
    binary = os.path.join(_hip_heuristic_cmake_build_dir, _CMAKE_BINARY_FILE)
    if cmake_executor is None:
        assert os.path.isfile(
            binary
        ), f"hipblaslt_heuristic_workspace: binary not found at {binary} after successful build"
    return binary


@pytest.fixture(scope="session")
def _hip_zero_mat_cmake_build_dir(gpu_arch: str | None, cmake_build_dir, cmake_executor) -> str:
    """Build hipblaslt_zero_mat via CMake (pins the ROCm HIP toolchain); return build dir."""
    if cmake_executor is None and not shutil.which("cmake"):
        pytest.fail(
            f"cmake not found in PATH ({os.environ.get('PATH', '')}) — install cmake on the test host "
            f"to build {_ZERO_MAT_BINARY}"
        )
    return cmake_build_dir(
        src=_ZERO_MAT_SRC_DIR,
        subdir="hipblaslt_zero_mat",
        gpu_arch=gpu_arch,
        compiler_mode="optional_auto",
        label="hipblaslt_zero_mat",
        sync_dirs=[_ZERO_MAT_SRC_DIR],
        artifact=_ZERO_MAT_BINARY + _EXE,
        target=_ZERO_MAT_BINARY,
    )


@pytest.fixture(scope="session")
def hipblaslt_zero_mat_binary(_hip_zero_mat_cmake_build_dir: str, cmake_executor) -> str:
    """Return absolute path to the compiled hipblaslt_zero_mat binary."""
    binary = os.path.join(_hip_zero_mat_cmake_build_dir, _ZERO_MAT_BINARY + _EXE)
    if cmake_executor is None:
        assert os.path.isfile(binary), f"hipblaslt_zero_mat: binary not found at {binary} after build"
    return binary


# ---------------------------------------------------------------------------
# Preinstalled hipBLASLt gtest client (hipblaslt-test)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def hipblaslt_test_binary(rock_dir: str, cmake_executor) -> str:
    """Return the preinstalled ``hipblaslt-test`` gtest client, failing setup when absent.

    Unlike the other binaries here this one is not built: it ships in the hipBLASLt
    clients package alongside its ~450 MB ``hipblaslt_gtest.data``, which the binary
    locates relative to its own install directory. It is therefore run by absolute
    path out of ``<rock_dir>/bin`` rather than copied.
    """
    binary = pathlib.Path(rock_dir) / "bin" / _HIPBLASLT_TEST_BINARY
    reason = (
        f"{_HIPBLASLT_TEST_BINARY} not found or not executable at {binary} — install the hipBLASLt "
        "clients package (pass --blas --tests to install_rocm_from_artifacts.py)"
    )
    if cmake_executor is None:
        if not (binary.is_file() and os.access(binary, os.X_OK)):
            pytest.fail(reason)
    elif not cmake_executor.run(f"test -x {shlex.quote(str(binary))}").ok:
        pytest.fail(reason)
    return str(binary)


#: Libraries that may carry the solution-selection knob. Since hipBLASLt builds
#: tensilelite as a shared library, the name lives in libtensilelite-host. On
#: Windows the DLLs sit in ``bin`` next to the other runtime DLLs.
_TENSILE_SELECTION_LIB_SUBDIR = "bin" if os.name == "nt" else "lib"
_TENSILE_SELECTION_LIBRARIES = (
    ("hipblaslt*.dll", "tensilelite-host*.dll") if os.name == "nt" else ("libhipblaslt.so*", "libtensilelite-host.so*")
)


@pytest.fixture(scope="session")
def require_tensile_solution_selection(rock_dir: str, cmake_executor, gpu_arch: str | None) -> None:
    """Fail setup when the installed hipBLASLt does not read the solution-selection knob.

    hipBLASLt accepts ``TENSILE_SOLUTION_SELECTION_METHOD`` silently, emitting no
    diagnostic even for a nonsense value, so a build that stopped honouring it would
    still run the unit tests to a clean pass while exercising nothing about StreamK.
    Probing the shipped libraries for the name keeps that degradation visible as a
    setup error rather than a skip.

    gfx950 is not probed: on MI350, Origami with Stream-K is the only selection
    strategy and the knob has no effect (hipBLASLt docs/how-to/how-to-use-streamk.rst).

    Best effort: when no library can be inspected the test proceeds rather than
    failing on an inconclusive result.
    """
    if (gpu_arch or "").startswith("gfx950"):
        return
    needle = _TENSILE_SELECTION_ENV
    lib_dir = pathlib.Path(rock_dir) / _TENSILE_SELECTION_LIB_SUBDIR
    reason = (
        f"no hipBLASLt library under {lib_dir} ({', '.join(_TENSILE_SELECTION_LIBRARIES)}) "
        f"references {needle}; this build cannot exercise StreamK solution selection"
    )

    if cmake_executor is not None:
        quoted = shlex.quote(str(lib_dir))
        globs = " ".join(f"{quoted}/{pattern}" for pattern in _TENSILE_SELECTION_LIBRARIES)
        probe = cmake_executor.run(f"grep -qa {needle} {globs} 2>/dev/null", timeout=120.0)
        # A non-zero exit means either "absent" or "could not read"; only treat a
        # readable-but-absent library as a failure.
        readable = cmake_executor.run(f'for f in {globs}; do [ -r "$f" ] && exit 0; done; exit 1')
        if not probe.ok and readable.ok:
            pytest.fail(reason)
        return

    # On Linux the .so, .so.N and .so.N.x.y names are links to one file; read each file once.
    libraries = list(
        dict.fromkeys(
            path.resolve() for pattern in _TENSILE_SELECTION_LIBRARIES for path in sorted(lib_dir.glob(pattern))
        )
    )
    inspected = False
    for library in libraries:
        try:
            if needle.encode() in library.read_bytes():
                return
            inspected = True
        except OSError as exc:
            logger.warning("Could not inspect %s for %s (%s)", library, needle, exc)
    if inspected:
        pytest.fail(reason)
    logger.warning("Could not inspect any of %s for %s; continuing", _TENSILE_SELECTION_LIBRARIES, needle)

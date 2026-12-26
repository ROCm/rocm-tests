# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
conftest.py -- Build fixture for RVS.

Checks for a pre-installed RVS binary first. If not found, clones
ROCmValidationSuite from GitHub using the framework's external_build
utility and builds from source via CMake.

Source: https://github.com/ROCm/ROCmValidationSuite
Binary: rvs
"""

from __future__ import annotations

import logging
import os
import pathlib
import re
import shlex

import pytest

from framework.executors.local_executor import run_cmd_get_stdout_stderr
from tests.common.gpu_pci_map import (
    ConfDirUnresolvedError,
    conf_filename_for,
    detect_gpu_conf_dir,
)
from tests.common.rvs import (
    binary_conf_root,
    build_rvs_env,
    build_rvs_from_source,
    detect_rvs_device_key,
    find_rvs_binary,
)
from tests.common.rvs_config_map import conf_dir_for_module, covers_module, device_name

logger = logging.getLogger(__name__)

_RVS_REPO_URL = "https://github.com/ROCm/ROCmValidationSuite.git"
_RVS_REF = os.environ.get("ROCM_TEST_RVS_REF", "master")

# Released discrete GPU families in the RVS qualification matrix (rvs_config_mapping.csv).
# APUs have no row there, so the single-GPU tests skip on them instead of failing setup.
_SINGLE_GPU_ARCHS = frozenset(
    {"gfx906", "gfx908", "gfx90a", "gfx942", "gfx950", "gfx1030", "gfx1100", "gfx1101", "gfx1200", "gfx1201"}
)
_GFX_RE = re.compile(r"\b(gfx[0-9a-f]+)\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Internal helpers kept for conf-file resolution (not in common — RVS-specific
# path-search logic that depends on both the installed conf layout and the
# source checkout layout simultaneously).
# ---------------------------------------------------------------------------


def _file_exists(path: pathlib.Path, cmake_executor=None) -> bool:
    if cmake_executor is None:
        return path.is_file()
    return cmake_executor.run(f"test -f {shlex.quote(str(path))}").ok


def _dir_exists(path: pathlib.Path, cmake_executor=None) -> bool:
    if cmake_executor is None:
        return path.is_dir()
    return cmake_executor.run(f"test -d {shlex.quote(str(path))}").ok


def _is_executable(path: pathlib.Path, cmake_executor=None) -> bool:
    if cmake_executor is None:
        return path.is_file() and os.access(path, os.X_OK)
    return cmake_executor.run(f"test -x {shlex.quote(str(path))}").ok


def _find_first(
    root: pathlib.Path,
    pattern: str,
    cmake_executor=None,
    *,
    want_dir: bool = False,
) -> pathlib.Path | None:
    if cmake_executor is None:
        if not root.exists():
            return None
        return next(
            (c for c in root.rglob(pattern) if (c.is_dir() if want_dir else c.is_file())),
            None,
        )
    probe = (
        f"find {shlex.quote(str(root))} -path {shlex.quote('*/' + pattern)} "
        f"-type {'d' if want_dir else 'f'} 2>/dev/null | head -n 1"
    )
    found = (cmake_executor.run(probe).stdout or "").strip()
    return pathlib.Path(found) if found else None


def _conf_dir_from_matrix(config_name: str, device_key: str) -> str:
    module = config_name[: -len(".conf")] if config_name.endswith(".conf") else config_name
    if not covers_module(module):
        pytest.skip(f"RVS {module} is not a module in the RVS config mapping")
    conf_dir = conf_dir_for_module(device_key, module)
    if conf_dir is None:
        pytest.skip(f"RVS {module} is not qualified on {device_name(device_key)} ({device_key})")
    return conf_dir


def _list_dir_entries(path: pathlib.Path, cmake_executor=None) -> list[str]:
    if cmake_executor is None:
        try:
            return [entry.name for entry in path.iterdir()]
        except OSError:
            return []
    result = cmake_executor.run(f"ls -1 {shlex.quote(str(path))}")
    return result.stdout.splitlines() if result.ok else []


def _resolve_ignoring_case(root: pathlib.Path, parts: tuple[str, ...], cmake_executor=None) -> pathlib.Path | None:
    current = root
    for part in parts:
        entries = _list_dir_entries(current, cmake_executor)
        match = next((entry for entry in entries if entry.lower() == part.lower()), None)
        if match is None:
            return None
        current = current / match
    return current


def _locate_under_roots(search_roots: list[pathlib.Path], parts: tuple[str, ...], cmake_executor=None) -> str | None:
    for root in search_roots:
        candidate = root.joinpath(*parts)
        if _file_exists(candidate, cmake_executor):
            return str(candidate)
    for root in search_roots:
        candidate = _resolve_ignoring_case(root, parts, cmake_executor)
        if candidate is not None:
            logger.debug("Resolved %s case-insensitively to %s", root.joinpath(*parts), candidate)
            return str(candidate)
    return None


def _detect_gfx_arch(rock_dir: str, ld_library_path: str, cmake_executor=None) -> tuple[str | None, str]:
    """Return the GPU arch rocminfo reports (such as ``gfx950``), or ``None``, and rocminfo's output."""
    cmd = f"env LD_LIBRARY_PATH={shlex.quote(ld_library_path)} {shlex.quote(f'{rock_dir}/bin/rocminfo')}"
    if cmake_executor is not None:
        output = cmake_executor.run(cmd).stdout or ""
    else:
        _rc, output, _stderr = run_cmd_get_stdout_stderr("bash", "-c", cmd, timeout=120, quiet=True)
    match = _GFX_RE.search(output or "")
    return (match.group(1).lower() if match else None), output or ""


def _detect_gpu_conf_dir(cmake_executor=None) -> str:
    try:
        return detect_gpu_conf_dir(cmake_executor=cmake_executor)
    except ConfDirUnresolvedError as exc:
        pytest.fail(str(exc))


def _collect_conf_roots(
    *paths: pathlib.Path | None,
    cmake_executor=None,
) -> list[pathlib.Path]:
    roots: list[pathlib.Path] = []
    for p in paths:
        if p is None:
            continue
        if cmake_executor is None:
            if p.is_dir():
                roots.append(p)
        elif cmake_executor.run(f"test -d {shlex.quote(str(p))}").ok:
            roots.append(p)
    return roots


def _resolve_conf_file(
    config_name: str,
    search_roots: list[pathlib.Path],
    cmake_executor=None,
    gpu_conf_dir: str = "",
) -> str | None:
    if gpu_conf_dir:
        gpu_config_name = conf_filename_for(gpu_conf_dir, config_name)
        resolved = _locate_under_roots(search_roots, (gpu_conf_dir, gpu_config_name), cmake_executor)
        if resolved:
            logger.info("Resolved config %s -> %s (GPU-specific: %s)", config_name, resolved, gpu_conf_dir)
            return resolved
        return None

    resolved = _locate_under_roots(search_roots, (config_name,), cmake_executor)
    if resolved:
        logger.info("Resolved config %s -> %s (matrix: top-level conf)", config_name, resolved)
        return resolved
    return None


def _rvs_install_base(rvs_source: str | None, cmake_executor=None) -> pathlib.Path | None:
    if not rvs_source:
        return None
    base = pathlib.Path(rvs_source) / "install"
    return base if _dir_exists(base, cmake_executor) else None


def _export_rvs_conf_root(
    rvs_source: str,
    rock_dir: str,
    install_base: pathlib.Path | None,
    rvs_binary: str | None = None,
    cmake_executor=None,
) -> None:
    install_conf = None
    if install_base is not None:
        install_conf = _find_first(
            install_base,
            "share/rocm-validation-suite/conf",
            cmake_executor,
            want_dir=True,
        )
    for root in (
        binary_conf_root(rvs_binary) if rvs_binary else None,
        install_conf,
        pathlib.Path(rock_dir) / "share" / "rocm-validation-suite" / "conf",
        pathlib.Path(rvs_source) / "rvs" / "conf",
    ):
        if root is not None and _dir_exists(root, cmake_executor):
            os.environ["ROCM_TEST_RVS_CONF_ROOT"] = str(root)
            return


def _export_transferbench_bin(
    rvs_binary: str,
    rock_dir: str,
    compiler_build_dir: str | None,
    install_base: pathlib.Path | None,
    cmake_executor=None,
) -> None:
    candidates = [
        pathlib.Path(rock_dir) / "bin" / "TransferBench",
        pathlib.Path(rvs_binary).parent / "TransferBench",
    ]
    if compiler_build_dir:
        build_root = pathlib.Path(compiler_build_dir) / "transferbench"
        candidates += [build_root / "TransferBench", build_root / "build" / "TransferBench"]
    if install_base is not None:
        installed = _find_first(install_base, "bin/TransferBench", cmake_executor)
        if installed is not None:
            candidates.append(installed)
    for candidate in candidates:
        if _is_executable(candidate, cmake_executor):
            os.environ["ROCM_TEST_TRANSFERBENCH_BIN"] = str(candidate)
            return


def export_rvs_env_paths(
    rvs_binary: str | None,
    rvs_source: str | None,
    rock_dir: str,
    *,
    transferbench_binary: str | None = None,
    compiler_build_dir: str | None = None,
    cmake_executor=None,
) -> None:
    """Publish resolved RVS / TransferBench paths into the environment.

    Not used by the tests in this directory, which take the paths from the
    fixtures directly. It exists for other suites that drive the same binaries
    and need the locations this conftest already resolved.

    Note: os.environ mutations here are safe because this function is called
    exclusively from session-scoped fixtures that run once before any test
    worker starts. xdist workers inherit the fully-populated environment from
    the master process, so no race condition exists.
    """
    if rvs_binary:
        os.environ["ROCM_TEST_RVS_BIN"] = rvs_binary

    install_base = _rvs_install_base(rvs_source, cmake_executor)
    if rvs_source:
        _export_rvs_conf_root(rvs_source, rock_dir, install_base, rvs_binary, cmake_executor)

    if transferbench_binary:
        os.environ["ROCM_TEST_TRANSFERBENCH_BIN"] = transferbench_binary
        return

    if rvs_binary:
        _export_transferbench_bin(rvs_binary, rock_dir, compiler_build_dir, install_base, cmake_executor)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def rvs_source(external_build, compiler_build_dir: str, cmake_executor) -> str:
    """Clone ROCmValidationSuite with submodules once per session; return source path."""
    from framework.executors.local_executor import run_cmd_get_stdout_stderr

    dest = pathlib.Path(compiler_build_dir) / "rvs" / "ROCmValidationSuite"
    src_dir = external_build.clone_repo(_RVS_REPO_URL, dest, ref=_RVS_REF)
    external_build.assert_license_present(src_dir)
    if cmake_executor is not None:
        cmake_executor.run(
            f"cd {shlex.quote(str(src_dir))} && git submodule update --init --recursive",
            timeout=120.0,
        )
    else:
        rc, _stdout, stderr = run_cmd_get_stdout_stderr(
            "git",
            "submodule",
            "update",
            "--init",
            "--recursive",
            cwd=str(src_dir),
            timeout=120,
        )
        if rc != 0:
            pytest.fail(f"git submodule update failed:\n{stderr}")
    return str(src_dir)


@pytest.fixture(scope="session")
def rvs_binary(
    rock_dir: str,
    rvs_source: str,
    compiler_build_dir: str,
    cmake_build_dir,
    cmake_executor,
    built_binary,
    external_build,
    gpu_arch: str | None,
) -> str:
    """Locate or build the RVS binary using the shared common installer."""
    # 1. Pre-installed
    preinstalled = find_rvs_binary(rock_dir, cmake_executor)
    if preinstalled:
        logger.info("Using pre-installed RVS: %s", preinstalled)
        return preinstalled

    # 2. Previously built under the source install tree
    src_dir = pathlib.Path(rvs_source)
    install_dir = src_dir / "install"
    previous = _find_first(install_dir, "bin/rvs", cmake_executor)
    if previous is not None:
        logger.info("Using previously built RVS: %s", previous)
        return str(previous)

    # 3. Build from source
    return build_rvs_from_source(
        rock_dir=rock_dir,
        external_build=external_build,
        compiler_build_dir=compiler_build_dir,
        cmake_build_dir_fn=cmake_build_dir,
        built_binary_fn=built_binary,
        executor=cmake_executor,
        version=_RVS_REF,
        gpu_arch=gpu_arch,
    )


@pytest.fixture(scope="session")
def gpu_conf_dir(cmake_executor) -> str:
    """Auto-detect GPU and return the matching RVS config directory name."""
    return _detect_gpu_conf_dir(cmake_executor)


@pytest.fixture(scope="session")
def rvs_single_gpu_arch(cmake_executor, rock_dir: str, ld_path: dict) -> str:
    """Return the GPU arch; skip on a family the RVS qualification matrix does not cover."""
    gfx, output = _detect_gfx_arch(rock_dir, ld_path.get("LD_LIBRARY_PATH", ""), cmake_executor)
    if gfx is None:
        pytest.fail(f"rocminfo under {rock_dir} reported no GPU arch:\n{output[-1500:]}")
    if gfx not in _SINGLE_GPU_ARCHS:
        pytest.skip(f"RVS has no qualified config for {gfx}; it covers {', '.join(sorted(_SINGLE_GPU_ARCHS))}")
    return gfx


@pytest.fixture(scope="session")
def rvs_env(rvs_binary: str, rock_dir: str, ld_path: dict) -> str:
    """Return ``VAR=value`` assignments for running RVS via ``env``."""
    return build_rvs_env(rvs_binary, rock_dir, ld_path.get("LD_LIBRARY_PATH", ""))


@pytest.fixture(scope="session")
def rvs_find_conf(rock_dir: str, rvs_source: str, cmake_executor, rvs_binary: str):
    """Return a factory that locates RVS config files with GPU-specific lookup."""
    device_key = detect_rvs_device_key(cmake_executor)
    rock_dir_path = pathlib.Path(rock_dir)
    install_conf = _find_first(
        pathlib.Path(rvs_source) / "install",
        "share/rocm-validation-suite/conf",
        cmake_executor,
        want_dir=True,
    )
    source_conf = pathlib.Path(rvs_source) / "rvs" / "conf"

    def _find_conf(config_name: str, *, gpu_conf_dir: str = "") -> str:
        del gpu_conf_dir
        conf_dir = _conf_dir_from_matrix(config_name, device_key)
        installed_conf = rock_dir_path / "share" / "rocm-validation-suite" / "conf"
        search_roots = _collect_conf_roots(
            binary_conf_root(rvs_binary),
            installed_conf,
            install_conf,
            source_conf,
            cmake_executor=cmake_executor,
        )

        resolved = _resolve_conf_file(config_name, search_roots, cmake_executor, conf_dir)
        if resolved:
            return resolved

        where = f"{conf_dir}/" if conf_dir else "the top-level conf"
        pytest.fail(
            f"RVS {config_name} is qualified on {device_name(device_key)} under {where}, "
            f"but that config is missing from {[str(r) for r in search_roots]}"
        )

    return _find_conf


@pytest.fixture(scope="session")
def transferbench_binary(
    rock_dir: str,
    compiler_build_dir: str,
    cmake_build_dir,
    cmake_executor,
    built_binary,
    request,
) -> str:
    """Locate or build TransferBench from the RVS external submodule."""
    for candidate in (
        pathlib.Path(rock_dir) / "bin" / "TransferBench",
        pathlib.Path(compiler_build_dir) / "transferbench" / "TransferBench",
        pathlib.Path(compiler_build_dir) / "transferbench" / "build" / "TransferBench",
    ):
        if _is_executable(candidate, cmake_executor):
            logger.info("Using TransferBench: %s", candidate)
            return str(candidate)

    rvs_source = request.getfixturevalue("rvs_source")
    tb_src = pathlib.Path(rvs_source) / "external" / "TransferBench"
    if not _file_exists(tb_src / "CMakeLists.txt", cmake_executor):
        pytest.fail(f"TransferBench source not found at {tb_src}. Ensure RVS submodules are initialized.")

    logger.info("Building TransferBench from source: %s", tb_src)
    build_dir = cmake_build_dir(
        src=str(tb_src),
        subdir="transferbench",
        extra_cmake_args=[
            f"-DROCM_PATH={rock_dir}",
            f"-DCMAKE_PREFIX_PATH={rock_dir}",
        ],
        compiler_mode="optional_auto",
        label="transferbench",
        artifact="TransferBench",
    )
    tb_bin = pathlib.Path(build_dir) / "TransferBench"
    if not tb_bin.is_file() and cmake_executor is None:
        pass
    return built_binary(str(tb_bin), "TransferBench")

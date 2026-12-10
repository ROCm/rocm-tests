# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Build fixtures for public ROCm/rocm-examples ports."""

from __future__ import annotations

import logging
import os
import pathlib
import re
import shlex
import subprocess

import pytest

from framework.plugins.os_deps_plugin import OS_DEPS

logger = logging.getLogger(__name__)

_ROCM_EXAMPLES_URL = "https://github.com/ROCm/rocm-examples.git"
# A commit on amd-mainline.
_ROCM_EXAMPLES_REF = os.environ.get("ROCM_TEST_ROCM_EXAMPLES_REF", "186a3fa8528e35c336ab13a6fc36418176b49fff")
_SUBDIR = "rocm_examples"

# Tier-1 system build deps rocm-examples CMake looks for (FFmpeg/OpenCV/GLFW/
# Vulkan/GLEW/GLM/VAAPI/elfutils). The minimal OSSCI container lacks these, so
# install them best-effort before configure (container runs as root). Missing
# deps otherwise fail the CMake configure (e.g. FindFFmpeg).
_SYSTEM_DEPS = [
    "libavcodec-dev",
    "libavformat-dev",
    "libavutil-dev",
    "libswscale-dev",
    "libavdevice-dev",
    "libopencv-dev",
    "libglfw3-dev",
    "libvulkan-dev",
    "glslang-tools",
    "libglew-dev",
    "libglm-dev",
    "libva-dev",
    "libdw-dev",
]


# Per-distro package names for _SYSTEM_DEPS used by OS_DEPS.
_SYSTEM_DEPS_SPEC = {
    "apt": _SYSTEM_DEPS,
    "dnf": [
        "ffmpeg-free-devel",
        "opencv-devel",
        "glfw-devel",
        "vulkan-devel",
        "glslang",
        "glew-devel",
        "glm-devel",
        "libva-devel",
        "elfutils-devel",
    ],
    "zypper": [
        "ffmpeg-devel",
        "opencv-devel",
        "libglfw-devel",
        "vulkan-devel",
        "glslang",
        "glew-devel",
        "glm-devel",
        "libva-devel",
        "elfutils-devel",
    ],
}

# Files under rock_dir a test category needs at run time, with the TheRock
# install flag (install_rocm_from_artifacts.py) that ships each.
_CATEGORY_FILES = {
    "tools": [("bin/rocgdb", "--debug-tools"), ("bin/rocprofv3", "--rocprofiler-sdk")],
    "profiler_sdk": [("share/rocprofiler-sdk/config.yaml", "--rocprofiler-sdk")],
}

# Sample groups rocm-examples configures only when CMake finds their component,
# so a missing component drops them without an error: group -> CTest name prefix.
_COMPONENT_GROUPS = {"RPP": "rpp_", "ROCgdb": "rocgdb-", "rocprofv3": "rocprofv3-"}


def _run_on_target(cmake_executor, cmd: str, timeout: float):
    """Run a command on the build target.

    Uses ``cmake_executor`` (the session ``SshExecutor``) so the deps land on the
    remote GPU node when ``--remote-node`` is set; falls back to a local
    ``subprocess`` when ``cmake_executor`` is ``None`` (local mode). Returns
    ``(exit_code, stdout, stderr)``.
    """
    if cmake_executor is not None:
        result = cmake_executor.run(cmd, timeout=timeout)
        return result.exit_code, result.stdout, result.stderr
    proc = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=timeout)
    return proc.returncode, proc.stdout, proc.stderr


def _install_system_deps(cmake_executor) -> None:
    """Install rocm-examples system build dependencies on the build target.

    Uses OS_DEPS for cross-distro package management. Runs on the remote
    node via ``cmake_executor`` when present, else locally via subprocess.
    Aborts on failure: a missing dep otherwise surfaces as an opaque CMake error.
    """
    result = OS_DEPS(_SYSTEM_DEPS_SPEC).install(executor=cmake_executor)
    if not result.ok:
        pytest.fail("rocm_examples system-deps install failed via OS_DEPS")


def _install_runtime_python_deps(cmake_executor, rock_dir: str) -> None:
    """Best-effort pip install of rocprofiler-compute requirements (needed by tools samples).

    Runs on the build target via ``cmake_executor`` (remote) or locally. The
    requirements file only ships with the profiler artifact, so a no-op when it
    is absent. A failed install is only logged; the rocprof-compute samples in
    the ``tools`` category then fail when they run.
    """
    reqs = os.path.join(rock_dir, "libexec", "rocprofiler-compute", "requirements.txt")
    cmd = f"test -f {reqs} && python3 -m pip install -q -r {reqs} || true"
    try:
        rc, _, err = _run_on_target(cmake_executor, cmd, timeout=900)
    except Exception as exc:
        logger.warning("rocm_examples runtime python-deps install failed: %s", exc)
        return
    if rc != 0:
        logger.warning("rocm_examples runtime python-deps install returned %d:\n%s", rc, err[-2000:])


def _ctest_names(cmake_executor, build_dir: str, regex: str | None = None) -> list[str]:
    """Return the CTest test names configured in *build_dir*, optionally filtered by ``-R regex``."""
    cmd = f"ctest --test-dir {shlex.quote(build_dir)} -N"
    if regex:
        cmd += f" -R {shlex.quote(regex)}"
    rc, out, err = _run_on_target(cmake_executor, cmd, timeout=300)
    if rc != 0:
        pytest.fail(f"ctest -N failed in {build_dir} (exit={rc}):\n{err[-2000:]}")
    return re.findall(r"^\s*Test\s+#\d+:\s+(\S+)", out, flags=re.MULTILINE)


def _require_groups(names: list[str], groups: tuple[str, ...], where: str) -> None:
    """Fail unless *names* holds a test from each of *groups* (keys of ``_COMPONENT_GROUPS``)."""
    missing = [g for g in groups if not any(n.startswith(_COMPONENT_GROUPS[g]) for n in names)]
    if missing:
        pytest.fail(
            f"{where}: no {', '.join(missing)} sample tests were configured; rocm-examples drops a sample "
            "group at configure time when CMake does not find its component"
        )


@pytest.fixture(scope="session")
def rocm_examples_repo(external_build, compiler_build_dir: str):
    """Clone ROCm/rocm-examples once per session; return the checkout path."""
    # One checkout per ref: a reused checkout lacks a commit the pin has moved to.
    dest = pathlib.Path(compiler_build_dir) / _SUBDIR / f"rocm-examples-{_ROCM_EXAMPLES_REF.replace('/', '_')}"
    repo = external_build.clone_repo(_ROCM_EXAMPLES_URL, dest, ref=_ROCM_EXAMPLES_REF)
    external_build.assert_license_present(repo)
    return repo


@pytest.fixture(scope="session")
def rocm_examples_build_dir(cmake_build_dir, cmake_executor, rock_dir: str, rocm_examples_repo) -> str:
    """Configure and build the ROCm/rocm-examples CTest suite."""
    _install_system_deps(cmake_executor)
    _install_runtime_python_deps(cmake_executor, rock_dir)
    # tolerate_build_failure: keep building the rest when one sample fails to
    # build; that sample shows up in CTest as "Not Run" and fails its category.
    return cmake_build_dir(
        src=str(rocm_examples_repo),
        subdir=_SUBDIR,
        extra_cmake_args=[
            f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={rock_dir}",
            "-DCMAKE_DISABLE_FIND_PACKAGE_rpp=ON",
        ],
        compiler_mode="optional_cxx_hip",
        artifact="bin/HIP-Basic/hip_bit_extract",
        label="rocm_examples",
        tolerate_build_failure=True,
    )


@pytest.fixture
def rocm_examples_category_build_dir(
    cmake_executor, rock_dir: str, rocm_examples_build_dir: str, category: str, pattern: str
) -> str:
    """Return the category build dir once the category's files are installed and it has tests configured."""
    where = f"rocm-examples category {category!r}"
    missing = [
        f"{rock_dir}/{path} (TheRock install flag {flag})"
        for path, flag in _CATEGORY_FILES.get(category, [])
        if _run_on_target(cmake_executor, f"test -e {shlex.quote(f'{rock_dir}/{path}')}", timeout=60)[0] != 0
    ]
    if missing:
        pytest.fail(f"{where} needs files this ROCm install lacks: {', '.join(missing)}")
    names = _ctest_names(cmake_executor, rocm_examples_build_dir, pattern)
    if not names:
        pytest.fail(f"{where}: no tests configured in {rocm_examples_build_dir}")
    if category == "tools":
        _require_groups(names, ("ROCgdb", "rocprofv3"), where)
    return rocm_examples_build_dir


@pytest.fixture(scope="session")
def rocm_examples_full_build_dir(cmake_build_dir, cmake_executor, rock_dir: str, rocm_examples_repo) -> str:
    """Build the whole suite, RPP examples included.

    A separate build tree, because the category build disables find_package(rpp).
    Fails setup when the RPP, ROCgdb or rocprofv3 samples were not configured.
    """
    # An install that carries RPP's CMake package without librpp makes
    # find_package(rpp) abort the whole configure, so name that up front.
    rpp_cmake = f"{rock_dir}/lib/cmake/rpp"
    rc, _, _ = _run_on_target(
        cmake_executor,
        f"test -d {shlex.quote(rpp_cmake)} && ! ls {shlex.quote(rock_dir)}/lib/librpp.so* >/dev/null 2>&1",
        timeout=60,
    )
    if rc == 0:
        pytest.fail(
            f"{rpp_cmake} is installed but {rock_dir}/lib/librpp.so* is not, so find_package(rpp) fails and "
            "the RPP examples cannot be configured; install the RPP library (TheRock install flag --rpp)"
        )
    _install_system_deps(cmake_executor)
    _install_runtime_python_deps(cmake_executor, rock_dir)
    build_dir = cmake_build_dir(
        src=str(rocm_examples_repo),
        subdir=f"{_SUBDIR}_full",
        extra_cmake_args=[f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={rock_dir}"],
        compiler_mode="optional_cxx_hip",
        artifact="bin/HIP-Basic/hip_bit_extract",
        label="rocm_examples_full",
        tolerate_build_failure=True,
    )
    names = _ctest_names(cmake_executor, build_dir)
    _require_groups(names, ("RPP", "ROCgdb", "rocprofv3"), "rocm-examples full build")
    return build_dir

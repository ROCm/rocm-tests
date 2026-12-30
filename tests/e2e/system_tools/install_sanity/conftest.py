# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""conftest.py -- Fixtures for the ROCm tarball and pip install sanity tests.

The tree under test is ``rock_dir`` when ``/etc/rocm_metadata.conf`` on the
target says ROCm was installed by the channel under test (tarball or pip).
Otherwise the newest matching nightly is installed into a temp dir on the
target and removed after the test: the multi-arch tarball is downloaded and
extracted, or ``rocm[libraries,devel,profiler]`` plus every device wheel is
pip-installed into a venv. All steps run on the target through
``_sanity_remote.py``.

Inputs (both required):
    ROCm version: ``ROCM_TEST_THEROCK_ROCM_VERSION`` or ``[therock] rocm_version``,
        the release line, e.g. ``10.4.0``.
    ``ROCM_TEST_INSTALL_SANITY_BUILD_ID``: ``YYYYMMDD[-run]`` for a nightly, ``rcN``
        for a release candidate, a full build name such as ``10.4.0a20261214``,
        or any other label to take the newest build of the release line.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import re
import shlex

import pytest

from framework.plugins.os_deps_plugin import OS_DEPS
from tests.e2e.system_tools.install_sanity._sanity_reports import write_files, write_reports

logger = logging.getLogger(__name__)

TAR_INDEX_URL = "https://rocm.nightlies.amd.com/tarball-multi-arch/"
PIP_INDEX_URL = "https://rocm.nightlies.amd.com/whl-multi-arch/"
BUILD_ID_ENV = "ROCM_TEST_INSTALL_SANITY_BUILD_ID"

_SCRIPT = Path(__file__).with_name("_sanity_remote.py").read_text(encoding="utf-8")
_RESULT_TAG = "INSTALL_SANITY_JSON="
_HEREDOC_END = "ROCM_INSTALL_SANITY_SCRIPT_END"
_METADATA_FILE = "/etc/rocm_metadata.conf"

_FULL_BUILD_RE = re.compile(r"\d+\.\d+\.\d+(?:a\d+|rc\d+)")
_NIGHTLY_BUILD_RE = re.compile(r"^(\d{8})(?:-\S*)?$")
_RC_BUILD_RE = re.compile(r"^rc[-_.]?(\d+)$", re.IGNORECASE)

# rocblas-bench and hipblas-bench link libgfortran.so.5, which the tarball does not bundle.
_GFORTRAN = {
    "apt": "libgfortran5",
    "dnf": "libgfortran",
    "yum": "libgfortran",
    "zypper": "libgfortran5",
    "*": "libgfortran5",
}

# Tarball: ~35 GB download plus extract. Pip: base wheels plus ~30 device wheels.
_INSTALL_TIMEOUT = 3600.0
_SANITY_TIMEOUT = 1800.0


@dataclass
class Install:
    """The tree to check and, for a fresh install, what the install step found."""

    channel: str  # "tar" or "whl"
    mode: str  # "in_place" or "download"
    prefix: str
    detail: dict = field(default_factory=dict)

    @property
    def artifact_subdir(self) -> str:
        return "tar_install_sanity" if self.channel == "tar" else "pip_install_sanity"

    @property
    def siblings(self) -> str:
        """How ``sanity`` finds the other wheel trees of a pip prefix."""
        return "prefix" if self.mode == "in_place" else "venv"

    @property
    def ok(self) -> bool:
        if self.mode == "in_place":
            return True
        if self.channel == "tar":
            return all(self.detail.get(k) for k in ("download_ok", "extract_ok", "layout_ok"))
        # A device-wheel gap is reported but does not block the sanity stage.
        return bool(self.detail.get("install_ok") or self.detail.get("layout_ok")) and bool(self.prefix)


def _run_remote(executor, args: list[str], timeout: float) -> dict:
    quoted = " ".join(shlex.quote(a) for a in args)
    result = executor.run(f"python3 - {quoted} << '{_HEREDOC_END}'\n{_SCRIPT}\n{_HEREDOC_END}", timeout=timeout)
    for line in reversed((result.stdout or "").splitlines()):
        if line.startswith(_RESULT_TAG):
            return json.loads(line[len(_RESULT_TAG) :])
    pytest.fail(
        f"install sanity helper '{args[0]}' gave no result (exit={result.exit_code}):\n"
        f"{(result.stdout or '')[-2000:]}\n{(result.stderr or '')[-2000:]}"
    )


def _install_method(text: str) -> str:
    """``INSTALLED_METHOD`` from rocm_metadata.conf text, or ""."""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if key.strip().upper() == "INSTALLED_METHOD":
            return value.strip().strip('"').strip("'")
    return ""


def version_filter(rocm_version: str, build_id: str) -> str:
    """Build selector: a tarball name must contain it, a pip version must start with it."""
    line, bid = rocm_version.strip(), build_id.strip()
    if _FULL_BUILD_RE.fullmatch(bid):
        return bid
    nightly = _NIGHTLY_BUILD_RE.match(bid)
    if nightly:
        return f"{line}a{nightly.group(1)}"
    rc = _RC_BUILD_RE.match(bid)
    if rc:
        return f"{line}rc{int(rc.group(1))}"
    return line


def _install(request, executor, framework_config, channel: str, method_token: str):
    """Shared body of the install fixtures; yields one ``Install``."""
    rocm_version = (framework_config.therock.rocm_version or "").strip()
    build_id = os.environ.get(BUILD_ID_ENV, "").strip()
    if not rocm_version or not build_id:
        pytest.fail(
            "ROCm version and build id are required: export ROCM_TEST_THEROCK_ROCM_VERSION (e.g. 10.4.0) "
            f"and {BUILD_ID_ENV} (e.g. 20261214, rc1 or 10.4.0a20261214)"
        )
    meta = executor.run(f"cat {_METADATA_FILE} 2>/dev/null || true")
    method = _install_method(meta.stdout or "")
    if method_token in method:
        yield Install(channel, "in_place", request.getfixturevalue("rock_dir"), {"install_method": method})
        return

    made = executor.run(f"mktemp -d /tmp/rocm_{channel}_sanity.XXXXXX")
    workdir = (made.stdout or "").strip()
    if not made.ok or not workdir:
        pytest.fail(f"mktemp failed on the target: {made.stderr}")
    command, index_url = ("install-tar", TAR_INDEX_URL) if channel == "tar" else ("install-pip", PIP_INDEX_URL)
    try:
        args = [command, index_url, version_filter(rocm_version, build_id), workdir]
        detail = _run_remote(executor, args, _INSTALL_TIMEOUT)
        files = detail.pop("files", {})
        prefix = detail.get("prefix") or ("" if channel == "whl" else workdir)
        install = Install(channel, "download", prefix, detail)
        for path in write_files(files, Path(framework_config.framework.artifact_dir) / install.artifact_subdir):
            logger.info("install report: %s", path)
        yield install
    finally:
        executor.run(f"rm -rf {shlex.quote(workdir)}", timeout=900)


def _ensure_gfortran(executor) -> None:
    """Install the Fortran runtime the tarball needs from the host; a gap stays visible in the log."""
    try:
        result = OS_DEPS(_GFORTRAN).install(executor=executor)
    except RuntimeError as exc:
        logger.warning("could not install the host Fortran runtime; Fortran-linked tools will fail: %s", exc)
        return
    if result.installed:
        logger.warning(
            "host lacked the Fortran runtime the tarball needs; installed %s (not bundled by ROCm)",
            ", ".join(result.installed),
        )


@pytest.fixture
def tar_install(request, target_executor, framework_config):
    """Yield the tarball ROCm tree to check; a downloaded tree is removed afterwards."""
    _ensure_gfortran(target_executor)
    yield from _install(request, target_executor, framework_config, "tar", "tar")


@pytest.fixture
def pip_install(request, target_executor, framework_config):
    """Yield the pip ROCm tree to check; a fresh venv is removed afterwards."""
    yield from _install(request, target_executor, framework_config, "whl", "pip")


@pytest.fixture
def install_sanity(target_executor, framework_config):
    """Return a callable that checks an ``Install``, writes the text reports, and returns the result."""
    rocm_version = (framework_config.therock.rocm_version or "").strip()
    artifacts = Path(framework_config.framework.artifact_dir)

    def _sanity(install: Install) -> dict:
        args = ["sanity", install.channel, install.prefix, rocm_version, install.siblings]
        report = _run_remote(target_executor, args, _SANITY_TIMEOUT)
        # No report for a missing prefix, so a stale one cannot read as a result.
        if not report["errors"]:
            for path in write_reports(report, artifacts / install.artifact_subdir):
                logger.info("report: %s", path)
        return report

    return _sanity

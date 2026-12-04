# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""AOTriton test area fixtures.

``aotriton_torch`` reads the provisioned torch wheel. ``pytorch_checkout`` checks out ROCm/pytorch at the
wheel's ``torch.version.git_version``. ``pytorch_ci_checkout`` installs PyTorch's CI requirements with
the installed torch pinned, then checks that the suite still imports that wheel. The fixtures are
function-scoped because ``pytorch_env`` depends on ``target_executor``. A failure in any of them is a
setup error.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import re
import shlex

import pytest

from tests.e2e.ml_frameworks.aotriton._constants import (
    CI_DEPS_TIMEOUT,
    CI_REQUIREMENTS,
    GIT_TIMEOUT,
    PROBE_TIMEOUT,
    PYTORCH_URL,
    REQUIRED_FILES,
    SPARSE_DIRS,
    TORCH_SERIES_ENV,
    suite_env,
)

logger = logging.getLogger(__name__)

_PROBE_PREFIX = "AOTRITON_TORCH="
_TORCH_PROBE = f"""
import json, os, torch
print({_PROBE_PREFIX!r} + json.dumps({{
    "version": torch.__version__,
    "git_version": str(getattr(torch.version, "git_version", "") or ""),
    "hip": str(getattr(torch.version, "hip", "") or ""),
    "file": os.path.realpath(torch.__file__),
    "cwd": os.path.realpath(os.getcwd()),
    "cuda": bool(torch.cuda.is_available()),
    "device_count": int(torch.cuda.device_count()),
}}))
"""
_SHA_RE = re.compile(r"[0-9a-f]{7,40}")
_SERIES_RE = re.compile(r"\d+\.\d+")


def _probe_torch(target_executor, torch_python: str, env: str, cwd: str) -> dict:
    """Import torch on the node from *cwd* under *env*; fail unless it is a ROCm build with a GPU."""
    command = f"cd {shlex.quote(cwd)} && {env} {shlex.quote(torch_python)} -c {shlex.quote(_TORCH_PROBE)}"
    result = target_executor.run(command, timeout=PROBE_TIMEOUT)
    lines = [line for line in result.stdout.splitlines() if line.startswith(_PROBE_PREFIX)]
    if not result.ok or not lines:
        pytest.fail(
            f"importing torch with {torch_python} from {cwd} failed (exit={result.exit_code}):\n"
            f"stdout: {result.stdout[-2000:]}\nstderr: {result.stderr[-2000:]}"
        )
    info: dict = json.loads(lines[-1][len(_PROBE_PREFIX) :])
    if not info["hip"] or not info["cuda"] or info["device_count"] < 1:
        pytest.fail(f"torch is not a ROCm build with a visible GPU, so the suite would run on CPU: {info}")
    return info


@pytest.fixture
def aotriton_torch(require_torch, torch_python: str, target_executor, ld_path: dict) -> dict:
    """Return the provisioned torch build: version, git_version, hip, file and visible GPU count.

    The probe runs from ``/`` so a ``torch/`` directory where the shell starts cannot stand in for the
    wheel. When ``ROCM_TEST_TORCH_SERIES`` names a torch line such as ``2.14``, a torch from another line
    is a setup error.
    """
    info = _probe_torch(target_executor, torch_python, suite_env(ld_path["LD_LIBRARY_PATH"]), "/")
    if not _SHA_RE.fullmatch(info["git_version"].lower()):
        pytest.fail(f"torch.version.git_version is not a commit SHA: {info['git_version']!r} ({info})")
    series = os.environ.get(TORCH_SERIES_ENV, "").strip()
    if series not in ("", "newest"):
        if not _SERIES_RE.fullmatch(series):
            pytest.fail(f"{TORCH_SERIES_ENV} must be a torch line such as 2.14, or newest; got {series!r}")
        if not info["version"].startswith(f"{series}."):
            pytest.fail(
                f"provisioned torch {info['version']} is not on the {series} line that {TORCH_SERIES_ENV} "
                f"asks for; pin one with --pre-install pytorch=...,torch=<{series}.x version>"
            )
    logger.info(
        "AOTriton suite: torch %s (git %s, hip %s) from %s, %d GPU(s) visible",
        info["version"],
        info["git_version"],
        info["hip"],
        info["file"],
        info["device_count"],
    )
    return info


def _sparse_checkout(target_executor, root: str) -> None:
    """Switch the clone to a cone-mode checkout of the root files and ``SPARSE_DIRS``.

    Where git defaults to non-cone patterns (git 2.34, for one), clone_repo's ``sparse-checkout set
    test`` checks out every ``test`` directory in the tree and drops the root files, pytest.ini included.
    """
    git = f"git -C {shlex.quote(root)}"
    dirs = " ".join(shlex.quote(name) for name in SPARSE_DIRS)
    result = target_executor.run(
        f"{git} config core.sparseCheckoutCone true && {git} sparse-checkout set {dirs}", timeout=GIT_TIMEOUT
    )
    if not result.ok:
        pytest.fail(
            f"sparse checkout of {' '.join(SPARSE_DIRS)} in {root} failed (exit={result.exit_code}):\n"
            f"stdout: {result.stdout[-2000:]}\nstderr: {result.stderr[-2000:]}"
        )


def _verify_checkout(target_executor, root: str, sha: str) -> None:
    """Fail unless *root* is at *sha*, has the files the run needs and has no ``torch/`` tree."""
    checks = [f'echo "head $(git -C {shlex.quote(root)} rev-parse HEAD)"']
    checks += [f"test -f {shlex.quote(f'{root}/{name}')} || echo 'missing {name}'" for name in REQUIRED_FILES]
    checks.append(f"test ! -e {shlex.quote(f'{root}/torch')} || echo 'present torch/'")
    result = target_executor.run("; ".join(checks), timeout=60.0)
    lines = result.stdout.splitlines()
    head = next((line[len("head ") :].strip() for line in lines if line.startswith("head ")), "")
    problems = [line for line in lines if line.startswith(("missing ", "present "))]
    if not head.lower().startswith(sha):
        problems.insert(0, f"HEAD is {head or 'unknown'}, expected {sha}")
    if problems:
        pytest.fail(
            f"ROCm/pytorch checkout at {root} is not usable: {'; '.join(problems)}\nstderr: {result.stderr[-1000:]}"
        )


@pytest.fixture
def pytorch_checkout(aotriton_torch: dict, external_build, compiler_build_dir: str, target_executor) -> str:
    """Check out ROCm/pytorch at the torch wheel's commit; return the checkout root on the node."""
    sha = aotriton_torch["git_version"].lower()
    # clone_repo never fetches into an existing clone, so each commit gets its own directory.
    dest = pathlib.Path(compiler_build_dir) / "aotriton" / f"pytorch-{sha[:12]}"
    try:
        test_dir = external_build.clone_repo(PYTORCH_URL, dest, ref=sha, sparse_subtree="test")
    except (AssertionError, RuntimeError) as exc:
        pytest.fail(
            f"torch {aotriton_torch['version']} was built from {sha}; "
            f"checking it out from {PYTORCH_URL} failed:\n{exc}"
        )
    root = os.path.abspath(pathlib.Path(test_dir).parent)
    _sparse_checkout(target_executor, root)
    _verify_checkout(target_executor, root, sha)
    external_build.assert_license_present(root)  # provenance guard
    return root


@pytest.fixture
def pytorch_ci_checkout(
    pytorch_checkout: str, aotriton_torch: dict, torch_python: str, target_executor, ld_path: dict
) -> str:
    """Install PyTorch's CI requirements with the installed torch pinned; return the checkout root.

    ``PIP_CONSTRAINT`` pins the installed torch, so pip cannot replace the wheel, and holds setuptools
    below 81. torch is then imported the way the suite imports it, from the checkout root under the
    suite environment, and must still be the provisioned wheel.
    """
    root = pytorch_checkout
    env = suite_env(ld_path["LD_LIBRARY_PATH"])
    pins = " ".join(shlex.quote(pin) for pin in ("setuptools<81", f"torch=={aotriton_torch['version']}"))
    install = "\n".join(
        (
            f"cd {shlex.quote(root)} || exit 1",
            "constraints=$(mktemp) || exit 1",
            f"printf '%s\\n' {pins} > \"$constraints\"",
            f'{env} PIP_CONSTRAINT="$constraints" {shlex.quote(torch_python)} -m pip install -r {CI_REQUIREMENTS}',
            "rc=$?",
            'rm -f "$constraints"',
            "exit $rc",
        )
    )
    result = target_executor.run(install, timeout=CI_DEPS_TIMEOUT)
    if not result.ok:
        pytest.fail(
            f"installing {CI_REQUIREMENTS} with torch=={aotriton_torch['version']} pinned failed "
            f"(exit={result.exit_code}):\nstdout: {result.stdout[-3000:]}\nstderr: {result.stderr[-3000:]}"
        )

    imported = _probe_torch(target_executor, torch_python, env, root)
    if imported["file"].startswith(imported["cwd"].rstrip("/") + "/"):
        pytest.fail(
            f"import guard: torch resolves to {imported['file']} inside the checkout, "
            f"not the provisioned wheel at {aotriton_torch['file']}"
        )
    changed = {
        key: (aotriton_torch[key], imported[key])
        for key in ("version", "git_version", "file")
        if aotriton_torch[key] != imported[key]
    }
    if changed:
        pytest.fail(f"after installing {CI_REQUIREMENTS} the suite would not import the provisioned torch: {changed}")
    return root

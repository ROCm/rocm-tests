# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Bare-metal ROCm wheel job for the HIP graph profiler suite.

Usage: ``python3 wheel_job.py <rocm_dir> <suite_dir>`` on the GPU host (stdlib
only, with ``tests/common/rocm_wheels`` next to this tree). Creates a CPython
3.12 venv, installs the torch (series 2.14 by default) and ``rocm[devel]``
wheels matching the ROCm build, activates the wheel SDK, installs pytest under
a ``torch==<wheel>`` constraint, checks that torch comes from the venv and sees
a GPU, then runs ``./run_all.sh`` from a private copy of ``suite_dir`` without
``CI``/``CIRCLECI``/``GITHUB_ACTIONS`` in its environment.

Optional overrides: those listed in ``wheel_setup.py``,
``ROCM_TEST_HGP_TIMEOUT_MIN`` (minutes, default 120; the suite cap and the
shared budget for setup commands; 0 or less for no cap at all),
``ROCM_TEST_HGP_SINGLE_TEST_FILE`` (run ``pytest -v <file>`` instead of
run_all.sh) and ``ROCM_TEST_HGP_HTML`` (``true`` adds pytest-html and
``--html``).

Output protocol: each setup stage prints ``HGP_STAGE=<stage>`` when it starts.
A setup failure prints ``HGP_SETUP_ERROR=<stage>`` and its message, then exits
2; any other job failure prints ``HGP_JOB_ERROR`` and exits 3. The suite output
sits between ``HGP_RUN_BEGIN`` and ``HGP_RUN_END``, followed by
``HGP_RUN_EXIT=<code>`` or ``HGP_RUN_TIMEOUT=<seconds>``.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "common" / "rocm_wheels"))
import wheel_setup as ws

DEFAULT_TIMEOUT_MIN = "120"
HTML_REPORT = "hip_graph_profiler_wheel_report.html"
HOST_CI_ENV_KEYS = ("CI", "CIRCLECI", "GITHUB_ACTIONS")
TRUE_VALUES = ("1", "true", "yes", "on")
IMPORT_GUARD = (
    "import json, pathlib, torch;"
    "venv_root=pathlib.Path({venv_dir!r}).resolve();"
    "torch_file=pathlib.Path(torch.__file__).resolve();"
    "print(json.dumps({{'version': torch.__version__,"
    "'git_version': getattr(torch.version, 'git_version', None),"
    "'file': str(torch_file), 'in_venv': venv_root in torch_file.parents,"
    "'cuda_available': torch.cuda.is_available(), 'device_count': torch.cuda.device_count()}}))"
)
DRIFT_CHECK = (
    "import torch; expected={expected!r}; actual=torch.__version__; "
    "assert actual == expected, f'torch drifted to {{actual}}, expected {{expected}}'"
)


def _resolve_inputs(rocm_dir: str) -> dict:
    timeout_min = os.environ.get("ROCM_TEST_HGP_TIMEOUT_MIN", DEFAULT_TIMEOUT_MIN)
    try:
        minutes = float(timeout_min)
    except ValueError as error:
        raise ws.SetupError("resolve_inputs", f"ROCM_TEST_HGP_TIMEOUT_MIN is not a number: {timeout_min!r}") from error
    ws.set_setup_budget(minutes)
    return {
        **ws.resolve_wheel_inputs(rocm_dir),
        "generate_html": os.environ.get("ROCM_TEST_HGP_HTML", "").strip().lower() in TRUE_VALUES,
        "single_test_file": os.environ.get("ROCM_TEST_HGP_SINGLE_TEST_FILE", ""),
        "suite_timeout": int(minutes * 60) if minutes > 0 else None,
    }


def _run_env(venv_python: str, sdk_envs: dict[str, str]) -> dict[str, str]:
    """Host env plus the SDK env, venv ``bin`` first on PATH and an empty PYTHONPATH."""
    envs = dict(sdk_envs)
    envs["PATH"] = f"{os.path.dirname(venv_python)}:{envs.get('PATH', '')}"
    envs["PYTHONPATH"] = ""
    return {**os.environ, **envs}


def _stage_suite(suite_dir: str, work: str) -> str:
    content_dir = os.path.join(work, "hip_graph_profiler_stability")
    try:
        shutil.copytree(suite_dir, content_dir, ignore=shutil.ignore_patterns("__pycache__"))
    except OSError as error:
        raise ws.SetupError("clone", f"Failed to copy the suite from {suite_dir}: {error}") from error
    if not os.path.isfile(os.path.join(content_dir, "run_all.sh")):
        raise ws.SetupError("clone", f"run_all.sh missing under {content_dir}")
    return content_dir


def _install_test_dependencies(
    venv_python: str, work: str, torch_version: str, generate_html: bool, sdk_envs: dict[str, str]
) -> None:
    constraints = os.path.join(work, "constraints.txt")
    with open(constraints, "w", encoding="utf-8") as handle:
        handle.write(f"torch=={torch_version}\n")
    packages = ["pytest", *(["pytest-html"] if generate_html else [])]
    env = _run_env(venv_python, sdk_envs)
    ws.check(
        "test_dependencies",
        [venv_python, "-m", "pip", "install", *packages],
        "Failed to install pytest dependencies into the venv",
        env={**env, "PIP_CONSTRAINT": constraints},
    )
    ws.check(
        "test_dependencies",
        [venv_python, "-c", DRIFT_CHECK.format(expected=torch_version)],
        "torch version changed after installing test dependencies",
        env=env,
    )
    pytest_bin = os.path.join(os.path.dirname(venv_python), "pytest")
    if not os.path.isfile(pytest_bin):
        raise ws.SetupError("test_dependencies", f"pytest console script not found at {pytest_bin} after pip install")


def _import_guard(venv_python: str, venv_dir: str, sdk_envs: dict[str, str], expected_torch: str) -> None:
    env = _run_env(venv_python, sdk_envs)
    output = ws.check(
        "import_guard",
        [venv_python, "-c", IMPORT_GUARD.format(venv_dir=venv_dir)],
        "torch import guard failed",
        cwd=venv_dir,
        env=env,
    )
    result = ws.last_json(output)
    if not result:
        raise ws.SetupError("import_guard", f"Could not parse torch import guard output:\n{ws.tail(output)}")
    if not result.get("in_venv"):
        raise ws.SetupError(
            "import_guard", f"torch must resolve inside the venv; got {result.get('file')} ({ws.context})"
        )
    if result.get("version") != expected_torch:
        raise ws.SetupError("import_guard", f"torch is {result.get('version')!r}, expected wheel {expected_torch!r}")
    if not result.get("cuda_available") or int(result.get("device_count") or 0) < 1:
        raise ws.SetupError(
            "import_guard",
            f"torch.cuda.is_available()={result.get('cuda_available')} "
            f"device_count={result.get('device_count')} ({ws.context})",
        )
    print(f"import_guard: {json.dumps(result)}", flush=True)
    ws.run(["sh", "-c", "command -v rocprofv3 || true"], env={**os.environ, **sdk_envs})


def _stage(name: str) -> None:
    print(f"HGP_STAGE={name}", flush=True)


def main(rocm_dir: str, suite_dir: str) -> None:
    # The suite must not see the outer pytest session's variables.
    for key in [key for key in os.environ if key.startswith("PYTEST_")]:
        del os.environ[key]
    work = tempfile.mkdtemp(prefix="hip-graph-profiler-wheel-")
    print(f"work={work}", flush=True)
    try:
        _stage("resolve_inputs")
        inputs = _resolve_inputs(rocm_dir)
        ws.set_context(inputs)
        venv_dir = os.path.join(work, "venv")
        _stage("create_venv")
        venv_python = ws.create_venv(venv_dir)
        _stage("wheel_select")
        torch_version = ws.select_torch(venv_python, inputs)
        print(f"selected wheel: {ws.set_context(inputs, torch=torch_version)}", flush=True)
        _stage("wheel_install")
        ws.install_wheels(venv_python, inputs, torch_version)
        _stage("rocm_sdk")
        sdk_envs = ws.activate_rocm_sdk(venv_python)
        _stage("clone")
        content_dir = _stage_suite(suite_dir, work)
        _stage("test_dependencies")
        _install_test_dependencies(venv_python, work, torch_version, inputs["generate_html"], sdk_envs)
        _stage("import_guard")
        _import_guard(venv_python, venv_dir, sdk_envs, torch_version)

        run_env = _run_env(venv_python, sdk_envs)
        removed = [key for key in HOST_CI_ENV_KEYS if key in run_env]
        for key in removed:
            run_env.pop(key)
        if removed:
            print(f"host env keys removed for test run: {removed}", flush=True)
        if inputs["single_test_file"]:
            cmd = [os.path.join(os.path.dirname(venv_python), "pytest"), "-v", inputs["single_test_file"]]
        else:
            cmd = ["./run_all.sh"]
        if inputs["generate_html"]:
            cmd.append(f"--html={HTML_REPORT}")
        print(f"suite timeout: {inputs['suite_timeout']} s", flush=True)
        ws.stream_run(cmd, content_dir, run_env, inputs["suite_timeout"], "HGP")
        if inputs["generate_html"] and not os.path.isfile(os.path.join(content_dir, HTML_REPORT)):
            raise ws.SetupError("test_dependencies", f"Expected HTML report was not generated: {HTML_REPORT}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    try:
        main(sys.argv[1], sys.argv[2])
    except ws.SetupError as exc:
        print(f"HGP_SETUP_ERROR={exc.stage}", flush=True)
        print(f"{exc.stage}: {exc}", flush=True)
        sys.exit(2)
    except Exception as exc:
        print("HGP_JOB_ERROR", flush=True)
        print(repr(exc), flush=True)
        sys.exit(3)

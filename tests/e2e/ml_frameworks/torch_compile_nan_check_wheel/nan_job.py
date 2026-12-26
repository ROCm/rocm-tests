# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Bare-metal ROCm wheel job for the torch.compile NaN check.

Usage: ``python3 nan_job.py <rocm_dir>`` on the GPU host (stdlib only, with
``tests/common/rocm_wheels`` next to this tree). Creates a CPython 3.12 venv,
installs the torch (series 2.14 by default) and ``rocm[devel]`` wheels matching
the ROCm build, activates the wheel SDK, installs transformers and einops from
PyPI under a ``torch==<wheel>`` constraint, checks that torch comes from the
venv and sees a GPU, then runs ``torch_compile_nan_test.py`` from this
directory without ``CI``/``CIRCLECI`` in its environment.

Optional overrides: those listed in ``wheel_setup.py``,
``ROCM_TEST_NAN_MODEL``, ``ROCM_TEST_NAN_BATCH_SIZE``,
``ROCM_TEST_NAN_SEQ_LENGTH``, ``ROCM_TEST_NAN_ITERATIONS``,
``ROCM_TEST_NAN_NO_COMPILE`` (boolean), ``ROCM_TEST_NAN_CHECK_TIMEOUT``
(seconds, default 1800; the script cap, 0 or less falls back to what is left
of the setup budget) and ``ROCM_TEST_NAN_TIMEOUT_MIN`` (minutes, default 60;
the shared budget for setup commands, 0 or less for none). Only values that
differ from the script defaults are passed to the script.

Output protocol: each setup stage prints ``NAN_STAGE=<stage>`` when it starts.
A setup failure prints ``NAN_SETUP_ERROR=<stage>`` and its message, then exits
2; any other job failure prints ``NAN_JOB_ERROR`` and exits 3. The script
output sits between ``NAN_RUN_BEGIN`` and ``NAN_RUN_END``, followed by
``NAN_RUN_EXIT=<code>`` or ``NAN_RUN_TIMEOUT=<seconds>``.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "common" / "rocm_wheels"))
import wheel_setup as ws

TEST_SCRIPT = "torch_compile_nan_test.py"
DEFAULT_CHECK_TIMEOUT_S = "1800"
DEFAULT_TIMEOUT_MIN = "60"
# The script's own argparse defaults; a value equal to one is not passed.
SCRIPT_DEFAULTS = (
    ("--model", "ROCM_TEST_NAN_MODEL", "amd/ReasonLite-0.6B"),
    ("--batch-size", "ROCM_TEST_NAN_BATCH_SIZE", "2"),
    ("--seq-length", "ROCM_TEST_NAN_SEQ_LENGTH", "128"),
    ("--iterations", "ROCM_TEST_NAN_ITERATIONS", "3"),
)
# Required by the script and the model code; unpinned so the run tracks what PyPI resolves.
TEST_DEPENDENCIES = ("transformers", "einops")
# transformers and datasets change behaviour when these are set.
HOST_CI_ENV_KEYS = ("CI", "CIRCLECI")
TRUE_VALUES = ("1", "true", "yes", "on", "enable", "enabled")
FALSE_VALUES = ("", "0", "false", "no", "off", "disable", "disabled")
# Run from a neutral directory with the script's directory first on sys.path, as `python <script>` sees it.
IMPORT_GUARD = """import json, pathlib, sys, sysconfig
sys.path.insert(0, {script_dir!r})
import torch
resolved = pathlib.Path(torch.__file__).resolve()
site = {{pathlib.Path(sysconfig.get_paths()[key]).resolve() for key in ('purelib', 'platlib')}}
venv = pathlib.Path({venv_dir!r}).resolve()
print(json.dumps({{
    'version': torch.__version__,
    'git_version': torch.version.git_version,
    'hip': getattr(torch.version, 'hip', None),
    'file': str(resolved),
    'in_site': any(item in resolved.parents for item in site),
    'in_venv': venv in resolved.parents,
    'cuda_available': bool(torch.cuda.is_available()),
    'device_count': int(torch.cuda.device_count()),
}}))
"""
DEPENDENCY_PROBE = """import json, einops, torch, transformers
print(json.dumps({
    'torch': torch.__version__,
    'transformers': transformers.__version__,
    'einops': einops.__version__,
}))
"""


def _setup_minutes() -> float:
    value = os.environ.get("ROCM_TEST_NAN_TIMEOUT_MIN", DEFAULT_TIMEOUT_MIN)
    try:
        return float(value)
    except ValueError as error:
        raise ws.SetupError("resolve_inputs", f"ROCM_TEST_NAN_TIMEOUT_MIN is not a number: {value!r}") from error


def _check_timeout() -> tuple[int | None, str]:
    """The script cap in seconds and where it came from; None when 0 or less."""
    value = os.environ.get("ROCM_TEST_NAN_CHECK_TIMEOUT")
    if value is None:
        return int(DEFAULT_CHECK_TIMEOUT_S), "default"
    try:
        seconds = float(value)
    except ValueError as error:
        raise ws.SetupError(
            "resolve_inputs", f"ROCM_TEST_NAN_CHECK_TIMEOUT must be a number of seconds, got {value!r}"
        ) from error
    return (int(seconds), "ROCM_TEST_NAN_CHECK_TIMEOUT") if seconds > 0 else (None, "ROCM_TEST_NAN_CHECK_TIMEOUT<=0")


def _positive_int(name: str, value: str) -> int:
    try:
        number = int(str(value).strip())
    except ValueError as error:
        raise ws.SetupError("resolve_inputs", f"{name} must be an integer, got {value!r}") from error
    if number <= 0:
        raise ws.SetupError("resolve_inputs", f"{name} must be > 0, got {number}")
    return number


def _no_compile() -> bool:
    value = os.environ.get("ROCM_TEST_NAN_NO_COMPILE")
    if value is None:
        return False
    text = value.strip().lower()
    if text in TRUE_VALUES:
        return True
    if text in FALSE_VALUES:
        return False
    raise ws.SetupError(
        "resolve_inputs", f"ROCM_TEST_NAN_NO_COMPILE expects a boolean value (e.g. 1 or 0), got {value!r}"
    )


def _script_options() -> list[str]:
    """Only values that differ from the script defaults, so a default run passes no options."""
    options, non_default = [], {}
    no_compile = _no_compile()
    for flag, name, default in SCRIPT_DEFAULTS:
        value = os.environ.get(name)
        if value is None:
            continue
        if flag != "--model":
            value = str(_positive_int(name, value))
        if value == default:
            continue
        options += [flag, value]
        non_default[flag.lstrip("-").replace("-", "_")] = value
    if no_compile:
        options.append("--no-compile")
        non_default["no_compile"] = True
    defaults = ", ".join(f"{flag.lstrip('-').replace('-', '_')}={value}" for flag, _, value in SCRIPT_DEFAULTS)
    if non_default:
        print(
            f"non-default options in use: {non_default}; results are NOT directly comparable "
            f"to the default run ({defaults}, torch.compile on)",
            flush=True,
        )
    else:
        print(
            f"no script options passed: {TEST_SCRIPT} uses its own defaults ({defaults}, torch.compile on)", flush=True
        )
    return options


def _resolve_inputs(rocm_dir: str) -> dict:
    ws.set_setup_budget(_setup_minutes())
    timeout, source = _check_timeout()
    inputs = ws.resolve_wheel_inputs(rocm_dir, "the host ROCm metadata")
    options = _script_options()
    script = str(pathlib.Path(__file__).resolve().parent / TEST_SCRIPT)
    if not os.path.isfile(script):
        raise ws.SetupError("resolve_inputs", f"{TEST_SCRIPT} not found at {script}")
    inputs.update(check_timeout=timeout, check_timeout_source=source, options=options, script=script)
    print(f"inputs: {inputs}", flush=True)
    print(f"script timeout: {f'{timeout}s' if timeout else 'disabled'} (source={source})", flush=True)
    return inputs


def _test_env(sdk_envs: dict[str, str]) -> dict[str, str]:
    """Host env plus the SDK env; PYTHONPATH stays as inherited."""
    return {**os.environ, **sdk_envs}


def _without_ci(env: dict[str, str]) -> dict[str, str]:
    removed = [key for key in HOST_CI_ENV_KEYS if key in env]
    print(f"host env keys removed for the run: {removed or 'none'}", flush=True)
    return {key: value for key, value in env.items() if key not in HOST_CI_ENV_KEYS}


def _install_test_dependencies(venv_python: str, work: str, torch_version: str, venv_dir: str, env: dict) -> None:
    """transformers and einops from PyPI, constrained so they cannot replace the ROCm torch wheel."""
    constraints = os.path.join(work, "constraints.txt")
    with open(constraints, "w", encoding="utf-8") as handle:
        handle.write(f"torch=={torch_version}\n")
    ws.check(
        "test_dependencies",
        [
            venv_python,
            "-m",
            "pip",
            "install",
            "--index-url",
            ws.PYPI_INDEX,
            "--upgrade-strategy",
            "only-if-needed",
            *TEST_DEPENDENCIES,
        ],
        f"Failed to install the required test dependencies {', '.join(TEST_DEPENDENCIES)}",
        True,
        env={**os.environ, "PIP_CONSTRAINT": constraints},
    )
    ws.check(
        "test_dependencies",
        [venv_python, "-m", "pip", "check"],
        "pip check failed after installing the test dependencies",
        True,
    )
    output = ws.check(
        "test_dependencies",
        [venv_python, "-c", DEPENDENCY_PROBE],
        f"Could not import torch and {', '.join(TEST_DEPENDENCIES)} from the venv",
        True,
        cwd=venv_dir,
        env=env,
    )
    versions = ws.last_json(output)
    if not versions:
        raise ws.SetupError(
            "test_dependencies", f"Could not parse the test-dependency versions ({ws.context}):\n{ws.tail(output)}"
        )
    if versions.get("torch") != torch_version:
        raise ws.SetupError(
            "test_dependencies",
            f"torch is {versions.get('torch')!r} after installing {', '.join(TEST_DEPENDENCIES)}, "
            f"expected the selected wheel {torch_version} ({ws.context})",
        )
    print(
        f"test dependencies: transformers={versions.get('transformers')} einops={versions.get('einops')} (unpinned)",
        flush=True,
    )


def _import_guard(venv_python: str, script_dir: str, venv_dir: str, env: dict[str, str]) -> dict:
    """torch must come from the venv wheel and see a GPU; the script would silently fall back to CPU."""
    output = ws.check(
        "import_guard",
        [venv_python, "-c", IMPORT_GUARD.format(script_dir=script_dir, venv_dir=venv_dir)],
        "torch import-path guard could not run",
        True,
        cwd=venv_dir,
        env=env,
    )
    result = ws.last_json(output)
    if not result:
        raise ws.SetupError(
            "import_guard", f"Could not parse the torch import guard output ({ws.context}):\n{ws.tail(output)}"
        )
    if not result.get("in_site") or not result.get("in_venv"):
        raise ws.SetupError(
            "import_guard", f"torch must resolve inside the wheel venv {venv_dir}; resolved {result} ({ws.context})"
        )
    if not result.get("cuda_available") or int(result.get("device_count") or 0) < 1:
        raise ws.SetupError(
            "import_guard",
            f"torch.cuda.is_available() is false or no device is visible after rocm_sdk init; "
            f"the script would run on CPU ({ws.context}): {result}",
        )
    print(
        f"torch resolves to the installed wheel: version={result.get('version')} "
        f"git_version={result.get('git_version')} hip={result.get('hip')} "
        f"file={result.get('file')} device_count={result.get('device_count')}",
        flush=True,
    )
    return result


def _stage(name: str) -> None:
    print(f"NAN_STAGE={name}", flush=True)


def main(rocm_dir: str) -> None:
    work = tempfile.mkdtemp(prefix="torch-compile-nan-wheel-")
    print(f"work={work}", flush=True)
    try:
        _stage("resolve_inputs")
        inputs = _resolve_inputs(rocm_dir)
        ws.set_context(inputs)
        venv_dir = os.path.join(work, "venv")
        _stage("create_venv")
        try:
            venv_python = ws.create_venv(venv_dir)
        except ws.SetupError as error:
            raise ws.SetupError(error.stage, f"{error} ({ws.context})") from error
        _stage("wheel_select")
        torch_version = ws.select_torch(venv_python, inputs)
        print(f"selected wheel: {ws.set_context(inputs, torch=torch_version)}", flush=True)
        suffix = f"+rocm{inputs['rocm_version']}"
        if not torch_version.endswith(suffix):
            raise ws.SetupError("wheel_select", f"torch {torch_version} must end with {suffix} ({ws.context})")
        _stage("wheel_install")
        ws.install_wheels(venv_python, inputs, torch_version, with_context=True)
        _stage("rocm_sdk")
        sdk_envs = ws.activate_rocm_sdk(venv_python)
        env = _test_env(sdk_envs)
        _stage("test_dependencies")
        _install_test_dependencies(venv_python, work, torch_version, venv_dir, env)
        _stage("import_guard")
        run_env = _without_ci(env)
        provenance = _import_guard(venv_python, os.path.dirname(inputs["script"]), venv_dir, run_env)
        print(
            f"traceability: {ws.context}, sdk_root={sdk_envs.get('ROCM_PATH')}, venv_python={venv_python}, "
            f"script={inputs['script']}, torch_file={provenance.get('file')}, "
            f"torch_git_version={provenance.get('git_version')}, device_count={provenance.get('device_count')}, "
            f"timeout={inputs['check_timeout']}s source={inputs['check_timeout_source']}",
            flush=True,
        )

        # 0 or less: the remaining setup budget applies instead.
        timeout = inputs["check_timeout"] or ws.setup_timeout()
        cmd = [venv_python, inputs["script"], *inputs["options"]]
        # cwd is the venv, not the test tree.
        print(f"running (cwd={venv_dir}): {' '.join(cmd)}", flush=True)
        ws.stream_run(cmd, venv_dir, run_env, timeout, "NAN")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    try:
        main(sys.argv[1])
    except ws.SetupError as exc:
        print(f"NAN_SETUP_ERROR={exc.stage}", flush=True)
        print(f"{exc.stage}: {exc}", flush=True)
        sys.exit(2)
    except Exception as exc:
        print("NAN_JOB_ERROR", flush=True)
        print(f"{exc!r} ({ws.context})", flush=True)
        sys.exit(3)

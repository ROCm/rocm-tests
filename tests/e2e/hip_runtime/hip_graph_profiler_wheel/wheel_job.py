# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Bare-metal ROCm wheel job for the HIP graph profiler suite.

Usage: ``python3 wheel_job.py <rocm_dir> <suite_dir>`` on the GPU host (stdlib
only). Creates a CPython 3.12 venv, installs the torch (series 2.14 by default)
and ``rocm[devel]`` wheels matching the ROCm build, activates the wheel SDK,
installs pytest under a ``torch==<wheel>`` constraint, checks that torch comes
from the venv and sees a GPU, then runs ``./run_all.sh`` from a private copy of
``suite_dir`` without ``CI``/``CIRCLECI``/``GITHUB_ACTIONS`` in its environment.

The ROCm version is ``INSTALLED_VERSION`` from ``/etc/rocm_metadata.conf``
when that file describes ``rocm_dir``, else the TheRock manifest version, else
``.info/version``.

Optional overrides: ``ROCM_TEST_ROCM_VERSION``, ``ROCM_TEST_GPU_ARCH``,
``ROCM_TEST_TORCH_SERIES``, ``ROCM_TEST_TORCH_INDEX_URL``,
``ROCM_TEST_ROCM_INDEX_URL``, ``ROCM_TEST_HGP_TIMEOUT_MIN`` (minutes, default
100; the suite cap and the shared budget for setup commands; 0 or less for no
cap at all), ``ROCM_TEST_HGP_SINGLE_TEST_FILE`` (run
``pytest -v <file>`` instead of run_all.sh) and ``ROCM_TEST_HGP_HTML``
(``true`` adds pytest-html and ``--html``).

Output protocol: each setup stage prints ``HGP_STAGE=<stage>`` when it starts.
A setup failure prints ``HGP_SETUP_ERROR=<stage>`` and its message, then exits
2; any other job failure prints ``HGP_JOB_ERROR`` and exits 3. The suite output
sits between ``HGP_RUN_BEGIN`` and ``HGP_RUN_END``, followed by
``HGP_RUN_EXIT=<code>`` or ``HGP_RUN_TIMEOUT=<seconds>``.
"""

from __future__ import annotations

import configparser
import contextlib
import glob
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request

PYPI_INDEX = "https://pypi.org/simple"
PYTHON312_TARBALL = (
    "https://github.com/astral-sh/python-build-standalone/releases/download/"
    "20261003/cpython-3.12.15+20261003-{arch}-unknown-linux-gnu-install_only.tar.gz"
)
DEFAULT_TORCH_SERIES = "2.14"
DEFAULT_TIMEOUT_MIN = "100"
HTML_REPORT = "hip_graph_profiler_wheel_report.html"
HOST_CI_ENV_KEYS = ("CI", "CIRCLECI", "GITHUB_ACTIONS")
TRUE_VALUES = ("1", "true", "yes", "on")
METADATA_FILE = "/etc/rocm_metadata.conf"
METADATA_INSTALL_METHODS = (
    "therock_tarball",
    "therock_wheel",
    "therock_native",
    "therock_native_multiarch",
    "therock_wheel_multiarch",
    "therock_native_multiarch_singledevice",
    "therock_native_multiarch_alldevice",
    "therock_tarball_multiarch_singledevice",
    "therock_tarball_multiarch_alldevice",
    "therock_whl_multiarch_singledevice",
    "therock_whl_multiarch_alldevice",
)
METADATA_KEYS = {"USER", "INSTALLED_METHOD", "ROCM_PATH", "DATE", "INSTALLED_VERSION", "IS_RELEASE"}
PROBE_TIMEOUT = 60
JOB_START = time.monotonic()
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


class SetupError(Exception):
    def __init__(self, stage: str, message: str) -> None:
        super().__init__(message)
        self.stage = stage


def _setup_timeout() -> float | None:
    """Setup commands share ``ROCM_TEST_HGP_TIMEOUT_MIN`` minus the time already spent."""
    with contextlib.suppress(ValueError):
        minutes = float(os.environ.get("ROCM_TEST_HGP_TIMEOUT_MIN", DEFAULT_TIMEOUT_MIN))
        remaining = minutes * 60 - (time.monotonic() - JOB_START)
        return remaining if minutes > 0 and remaining > 0 else None
    return None


def _run(cmd: list[str], timeout: float | None = None, **kwargs) -> subprocess.CompletedProcess[str]:
    print("+ " + " ".join(cmd), flush=True)
    limit = timeout if timeout is not None else _setup_timeout()
    try:
        return subprocess.run(
            cmd, check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=limit, **kwargs
        )
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else exc.stdout or ""
        return subprocess.CompletedProcess(cmd, -9, f"{output}\ntimed out after {limit:.0f} s")


def _tail(text: str, lines: int = 25) -> str:
    return "\n".join((text or "").strip().splitlines()[-lines:])


def _check(stage: str, cmd: list[str], message: str, **kwargs) -> str:
    proc = _run(cmd, **kwargs)
    if proc.returncode != 0:
        raise SetupError(stage, f"{message}\n{_tail(proc.stdout)}")
    return proc.stdout or ""


def _last_json(text: str) -> dict | None:
    for line in reversed((text or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            with contextlib.suppress(json.JSONDecodeError):
                return json.loads(line)
    return None


def normalize_rocm_version(installed: str) -> str:
    """``X.Y.Z-RCN`` -> ``X.Y.ZrcN``, ``X.Y.Z-YYYYMMDD`` -> ``X.Y.ZaYYYYMMDD``; other suffixes are dropped."""
    version = str(installed).strip()
    base, _, suffix = version.partition("-")
    if suffix.upper().startswith("RC"):
        return base + suffix.lower()
    if suffix.isdigit() and len(suffix) == 8:
        return base + "a" + suffix
    match = re.fullmatch(r"(\d+\.\d+\.\d+)(RC\d+)", version, re.IGNORECASE)
    if match:
        return match.group(1) + match.group(2).lower()
    return base


def _metadata_version(rocm_dir: str) -> str | None:
    """``INSTALLED_VERSION`` when the metadata file describes ``rocm_dir`` ("" if it fails validation), else None."""
    parser = configparser.ConfigParser()
    parser.optionxform = str
    try:
        if not parser.read(METADATA_FILE):
            return None
    except configparser.Error:
        return ""
    data = dict(parser.defaults())
    path = data.get("ROCM_PATH", "")
    if path and os.path.realpath(path) != os.path.realpath(rocm_dir):
        return None
    data.setdefault("IS_RELEASE", "False")
    try:
        valid_date = bool(time.strptime(data.get("DATE", ""), "%Y-%m-%dT%H:%M:%SZ"))
    except ValueError:
        valid_date = False
    valid = (
        METADATA_KEYS <= set(data) <= METADATA_KEYS | {"INSTALLED_GFX_TARGET"}
        and data["INSTALLED_METHOD"] in METADATA_INSTALL_METHODS
        and valid_date
        and re.search(r"^\d+\.\d+\.\d+(?:-(?:\d+|RC))?", data["INSTALLED_VERSION"]) is not None
        and data["IS_RELEASE"] in ("True", "False", "true", "false")
    )
    return data["INSTALLED_VERSION"] if valid else ""


def _installed_rocm_version(rocm_dir: str) -> str:
    """Metadata file version, else the TheRock manifest version, else ``.info/version``."""
    version = _metadata_version(rocm_dir)
    if version is not None:
        return version
    manifest = os.path.join(rocm_dir, "share", "therock", "therock_manifest.json")
    with contextlib.suppress(OSError, ValueError):
        with open(manifest, encoding="utf-8") as handle:
            version = str(json.load(handle).get("rocm_package_version") or "").strip()
        if version:
            return version
    for name in ("version", "version-dev"):
        with contextlib.suppress(OSError):
            with open(os.path.join(rocm_dir, ".info", name), encoding="utf-8") as handle:
                version = handle.read().strip()
            if version:
                return version
    return ""


def index_urls(rocm_version: str) -> tuple[str, str]:
    """``(framework_index, sdk_index)``: prerelease host for RC builds, nightly otherwise."""
    host = "https://rc.repo.amd.com" if "rc" in rocm_version.lower() else "https://nightly.repo.amd.com"
    return f"{host}/rocm/pytorch/whl-next/", f"{host}/rocm/whl-next/"


def _resolve_inputs(rocm_dir: str) -> dict:
    rocm_version = os.environ.get("ROCM_TEST_ROCM_VERSION") or _installed_rocm_version(rocm_dir)
    if not rocm_version:
        raise SetupError(
            "resolve_inputs", f"Could not read the ROCm version of {rocm_dir}; set ROCM_TEST_ROCM_VERSION."
        )
    rocm_version = normalize_rocm_version(rocm_version)

    gpu_arch = os.environ.get("ROCM_TEST_GPU_ARCH", "")
    if not gpu_arch:
        enumerator = os.path.join(rocm_dir, "bin", "rocm_agent_enumerator")
        lines = (_run([enumerator]).stdout or "").strip().splitlines() if os.path.isfile(enumerator) else []
        gpu_arch = lines[-1].strip() if lines else ""
        if not gpu_arch:
            raise SetupError(
                "resolve_inputs", "Could not detect GPU arch via rocm_agent_enumerator; set ROCM_TEST_GPU_ARCH."
            )

    index_url = os.environ.get("ROCM_TEST_TORCH_INDEX_URL", "")
    rocm_index_url = os.environ.get("ROCM_TEST_ROCM_INDEX_URL", "")
    if not index_url or not rocm_index_url:
        default_index, default_rocm_index = index_urls(rocm_version)
        index_url = index_url or default_index
        rocm_index_url = rocm_index_url or default_rocm_index

    timeout_min = os.environ.get("ROCM_TEST_HGP_TIMEOUT_MIN", DEFAULT_TIMEOUT_MIN)
    try:
        minutes = float(timeout_min)
    except ValueError as error:
        raise SetupError("resolve_inputs", f"ROCM_TEST_HGP_TIMEOUT_MIN is not a number: {timeout_min!r}") from error
    suite_timeout = int(minutes * 60) if minutes > 0 else None

    return {
        "rocm_version": rocm_version,
        "gpu_arch": gpu_arch,
        "torch_series": os.environ.get("ROCM_TEST_TORCH_SERIES") or DEFAULT_TORCH_SERIES,
        "index_url": index_url,
        "rocm_index_url": rocm_index_url,
        "generate_html": os.environ.get("ROCM_TEST_HGP_HTML", "").strip().lower() in TRUE_VALUES,
        "single_test_file": os.environ.get("ROCM_TEST_HGP_SINGLE_TEST_FILE", ""),
        "suite_timeout": suite_timeout,
    }


def _host_python312() -> str | None:
    python = shutil.which("python3.12")
    if not python:
        return None
    version = _run([python, "--version"], timeout=PROBE_TIMEOUT)
    if version.returncode != 0 or "Python 3.12." not in (version.stdout or ""):
        return None
    return python if _run([python, "-c", "import venv, ensurepip"], timeout=PROBE_TIMEOUT).returncode == 0 else None


def _extract_tarball(tarball: str, dest: str) -> None:
    """Extract member by member, refusing any path or link target that leaves ``dest``."""
    root = os.path.realpath(dest)
    with tarfile.open(tarball) as archive:
        for member in archive.getmembers():
            if os.path.isabs(member.name) or ".." in member.name.split("/"):
                raise RuntimeError(f"unsafe path in archive: {member.name}")
            target = os.path.realpath(os.path.join(root, member.name))
            if not target.startswith(root + os.sep):
                raise RuntimeError(f"unsafe path in archive: {member.name}")
            if member.issym() or member.islnk():
                base = os.path.dirname(target) if member.issym() else root
                link = os.path.realpath(os.path.join(base, member.linkname))
                if os.path.isabs(member.linkname) or not link.startswith(root + os.sep):
                    raise RuntimeError(f"unsafe link in archive: {member.name} -> {member.linkname}")
            if hasattr(tarfile, "data_filter"):
                archive.extract(member, root, filter="data")
            else:
                archive.extract(member, root)


def _standalone_python312(work: str) -> str:
    machine = platform.machine()
    arch = {"aarch64": "aarch64", "arm64": "aarch64"}.get(machine, machine)
    url = os.environ.get("PYTHON312_TARBALL_URL")
    if not url and arch not in ("x86_64", "aarch64"):
        raise RuntimeError(f"No host python3.12 and no standalone CPython for CPU arch {machine!r}")
    url = url or PYTHON312_TARBALL.format(arch=arch)
    tarball = os.path.join(work, "python312_standalone.tar.gz")
    extract = os.path.join(work, "python312_standalone")
    try:
        with urllib.request.urlopen(url, timeout=300) as response, open(tarball, "wb") as out:
            shutil.copyfileobj(response, out)
        _extract_tarball(tarball, extract)
    except Exception as error:
        raise RuntimeError(f"Failed to download/extract standalone CPython 3.12 from {url}: {error}") from error
    python = os.path.join(extract, "python", "bin", "python3.12")
    version = _run([python, "--version"], timeout=PROBE_TIMEOUT) if os.path.isfile(python) else None
    if version is None or "Python 3.12." not in (version.stdout or ""):
        raise RuntimeError(f"Standalone CPython from {url} is not Python 3.12")
    return python


def _make_venv(python312: str, venv_dir: str) -> str | None:
    shutil.rmtree(venv_dir, ignore_errors=True)
    if _run([python312, "-m", "venv", venv_dir]).returncode != 0:
        return None
    venv_python = os.path.join(venv_dir, "bin", "python")
    probe = _run([venv_python, "-c", "import sys; print(sys.version)"], timeout=PROBE_TIMEOUT)
    return venv_python if probe.returncode == 0 and "3.12." in (probe.stdout or "") else None


def _create_venv(venv_dir: str) -> str:
    """Host python3.12 venv, else a standalone CPython 3.12; never the host python3."""
    try:
        python312 = _host_python312()
        venv_python = _make_venv(python312, venv_dir) if python312 else None
        if venv_python is None:
            python312 = _standalone_python312(os.path.dirname(venv_dir))
            venv_python = _make_venv(python312, venv_dir)
            if venv_python is None:
                raise RuntimeError(f"Failed to create venv at {venv_dir} with {python312}")
    except RuntimeError as error:
        raise SetupError("create_venv", str(error)) from error
    _check(
        "create_venv",
        [venv_python, "-m", "pip", "install", "-q", "-U", "pip", "setuptools", "wheel"],
        "Failed to bootstrap pip/setuptools/wheel in venv",
    )
    return venv_python


def _available_versions(venv_python: str, package: str, index_url: str) -> list[str]:
    proc = _run([venv_python, "-m", "pip", "index", "versions", package, "--index-url", index_url, "--pre"])
    output = proc.stdout or ""
    if proc.returncode != 0 or "No matching distribution found" in output:
        return []
    line = next((item for item in output.splitlines() if item.strip().startswith("Available versions:")), "")
    return [version.strip() for version in line.split(":", 1)[-1].split(",") if version.strip()]


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version.split("+", 1)[0]))


def _select_torch(venv_python: str, inputs: dict) -> str:
    """Promote a bare ``X.Y.Z`` to the newest dated wheel suffix, then pick the newest matching torch."""
    versions = _available_versions(venv_python, "torch", inputs["index_url"])
    series = inputs["torch_series"]
    rocm_version = inputs["rocm_version"]
    if re.fullmatch(r"\d+\.\d+\.\d+", rocm_version):
        dated = [
            version
            for version in versions
            if version.startswith(f"{series}.") and re.search(rf"\+rocm{re.escape(rocm_version)}a\d{{8}}$", version)
        ]
        if not dated:
            raise SetupError(
                "wheel_select",
                f"Host reported bare ROCm {rocm_version}, but no dated torch {series}.x wheel was found at "
                f"{inputs['index_url']}; set ROCM_TEST_ROCM_VERSION explicitly.",
            )
        newest = max(dated, key=lambda value: int(re.search(r"a(\d{8})$", value).group(1)))
        inputs["rocm_version"] = newest.split("+rocm", 1)[1]
        print(f"bare ROCm {rocm_version} resolved to {inputs['rocm_version']}", flush=True)
    suffix = re.escape(inputs["rocm_version"])
    matches = [v for v in versions if re.search(rf"\+rocm{suffix}$", v) and v.startswith(f"{series}.")]
    if not matches:
        raise SetupError(
            "wheel_select",
            f"No torch {series}.x wheel matching +rocm{inputs['rocm_version']} at {inputs['index_url']}",
        )
    return max(matches, key=_version_key)


def _install_wheels(venv_python: str, inputs: dict, torch_version: str) -> None:
    gpu_arch = inputs["gpu_arch"]
    _check(
        "wheel_install",
        [
            venv_python,
            "-m",
            "pip",
            "install",
            "--index-url",
            inputs["index_url"],
            "--extra-index-url",
            inputs["rocm_index_url"],
            "--extra-index-url",
            PYPI_INDEX,
            "--pre",
            f"torch[device-{gpu_arch}]=={torch_version}",
            f"rocm[devel,device-{gpu_arch}]=={inputs['rocm_version']}",
        ],
        "Failed to install torch/rocm[devel] wheels",
    )
    _check("wheel_install", [venv_python, "-m", "pip", "check"], "pip check failed after wheel installation")


def _ensure_linker_names(lib_dir: str) -> None:
    """``libfoo.so`` -> ``libfoo.so.N`` when only the versioned soname ships."""
    for versioned in glob.glob(os.path.join(lib_dir, "lib*.so.*")):
        linker = versioned.split(".so.", 1)[0] + ".so"
        if not os.path.exists(linker):
            with contextlib.suppress(OSError):
                os.symlink(os.path.basename(versioned), linker)


def _activate_rocm_sdk(venv_python: str) -> dict[str, str]:
    """``rocm_sdk init`` and the env later commands need; ROCm comes from the venv SDK, not the host."""
    try:
        _check("rocm_sdk", [venv_python, "-m", "rocm_sdk", "init", "--quiet"], "rocm_sdk init failed")
        root = _check("rocm_sdk", [venv_python, "-m", "rocm_sdk", "path", "--root"], "rocm_sdk path --root failed")
        rocm_path = root.strip()
        if not rocm_path or not os.path.isfile(os.path.join(rocm_path, "bin", "hipcc")):
            raise RuntimeError(f"No hipcc under wheel SDK root {rocm_path!r}")
        candidates = (os.path.join(rocm_path, "llvm", "bin"), os.path.join(rocm_path, "lib", "llvm", "bin"))
        clang_bin = next((path for path in candidates if os.path.isfile(os.path.join(path, "clang++"))), None)
        if not clang_bin:
            raise RuntimeError("No clang++ under wheel SDK root; checked " + " and ".join(candidates))
        gcc = shutil.which("gcc") or ""
        gxx = shutil.which("g++") or ""
        if not gxx:
            raise RuntimeError("Host g++ is required for JIT compilation")
    except RuntimeError as error:
        raise SetupError("rocm_sdk", str(error)) from error

    site_dir = os.path.dirname(rocm_path)
    lib_dirs = [
        path
        for path in (
            os.path.join(rocm_path, "lib"),
            os.path.join(rocm_path, "lib64"),
            os.path.join(rocm_path, "lib", "llvm", "lib"),
            *glob.glob(os.path.join(site_dir, "_rocm_sdk_core*", "lib")),
            *glob.glob(os.path.join(site_dir, "_rocm_sdk_libraries*", "lib")),
        )
        if os.path.isdir(path)
    ]
    for lib_dir in lib_dirs:
        _ensure_linker_names(lib_dir)
    venv_bin = os.path.dirname(venv_python)
    libs = ":".join(lib_dirs)
    return {
        "ROCM_PATH": rocm_path,
        "ROCM_HOME": rocm_path,
        "HIP_PATH": rocm_path,
        "HIP_PLATFORM": "amd",
        "HIPCC": os.path.join(rocm_path, "bin", "hipcc"),
        "HIP_CLANG_PATH": clang_bin,
        "CC": gcc or gxx,
        "CXX": gxx,
        "CMAKE_C_COMPILER": gcc or gxx,
        "CMAKE_CXX_COMPILER": gxx,
        "PATH": f"{venv_bin}:{rocm_path}/bin:{rocm_path}/lib/llvm/bin:{os.environ.get('PATH', '')}",
        "LD_LIBRARY_PATH": f"{libs}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        "LIBRARY_PATH": f"{libs}:{os.environ.get('LIBRARY_PATH', '')}",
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
        raise SetupError("clone", f"Failed to copy the suite from {suite_dir}: {error}") from error
    if not os.path.isfile(os.path.join(content_dir, "run_all.sh")):
        raise SetupError("clone", f"run_all.sh missing under {content_dir}")
    return content_dir


def _install_test_dependencies(
    venv_python: str, work: str, torch_version: str, generate_html: bool, sdk_envs: dict[str, str]
) -> None:
    constraints = os.path.join(work, "constraints.txt")
    with open(constraints, "w", encoding="utf-8") as handle:
        handle.write(f"torch=={torch_version}\n")
    packages = ["pytest", *(["pytest-html"] if generate_html else [])]
    env = _run_env(venv_python, sdk_envs)
    _check(
        "test_dependencies",
        [venv_python, "-m", "pip", "install", *packages],
        "Failed to install pytest dependencies into the venv",
        env={**env, "PIP_CONSTRAINT": constraints},
    )
    _check(
        "test_dependencies",
        [venv_python, "-c", DRIFT_CHECK.format(expected=torch_version)],
        "torch version changed after installing test dependencies",
        env=env,
    )
    pytest_bin = os.path.join(os.path.dirname(venv_python), "pytest")
    if not os.path.isfile(pytest_bin):
        raise SetupError("test_dependencies", f"pytest console script not found at {pytest_bin} after pip install")


def _import_guard(venv_python: str, venv_dir: str, sdk_envs: dict[str, str], expected_torch: str) -> None:
    env = _run_env(venv_python, sdk_envs)
    output = _check(
        "import_guard",
        [venv_python, "-c", IMPORT_GUARD.format(venv_dir=venv_dir)],
        "torch import guard failed",
        cwd=venv_dir,
        env=env,
    )
    result = _last_json(output)
    if not result:
        raise SetupError("import_guard", f"Could not parse torch import guard output:\n{_tail(output)}")
    if not result.get("in_venv"):
        raise SetupError("import_guard", f"torch must resolve inside the venv; got {result.get('file')}")
    if result.get("version") != expected_torch:
        raise SetupError("import_guard", f"torch is {result.get('version')!r}, expected wheel {expected_torch!r}")
    if not result.get("cuda_available") or int(result.get("device_count") or 0) < 1:
        raise SetupError(
            "import_guard",
            f"torch.cuda.is_available()={result.get('cuda_available')} device_count={result.get('device_count')}",
        )
    print(f"import_guard: {json.dumps(result)}", flush=True)
    _run(["sh", "-c", "command -v rocprofv3 || true"], env={**os.environ, **sdk_envs})


def _run_suite(cmd: list[str], cwd: str, env: dict[str, str], timeout: int | None) -> None:
    """Stream the suite output; on timeout kill its whole process group."""
    print("HGP_RUN_BEGIN", flush=True)
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True
    )

    def _pump() -> None:
        for chunk in iter(lambda: proc.stdout.readline(), b""):
            sys.stdout.write(chunk.decode("utf-8", "replace"))
            sys.stdout.flush()

    reader = threading.Thread(target=_pump, daemon=True)
    reader.start()
    try:
        exit_code = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, sig)
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=30)
                break
        reader.join(timeout=30)
        print("\nHGP_RUN_END", flush=True)
        print(f"HGP_RUN_TIMEOUT={timeout}", flush=True)
        return
    reader.join()
    print("\nHGP_RUN_END", flush=True)
    print(f"HGP_RUN_EXIT={exit_code}", flush=True)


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
        venv_dir = os.path.join(work, "venv")
        _stage("create_venv")
        venv_python = _create_venv(venv_dir)
        _stage("wheel_select")
        torch_version = _select_torch(venv_python, inputs)
        print(
            "selected wheel: "
            + ", ".join(f"{key}={inputs[key]}" for key in ("rocm_version", "gpu_arch", "torch_series", "index_url"))
            + f", rocm_index_url={inputs['rocm_index_url']}, torch={torch_version}",
            flush=True,
        )
        _stage("wheel_install")
        _install_wheels(venv_python, inputs, torch_version)
        _stage("rocm_sdk")
        sdk_envs = _activate_rocm_sdk(venv_python)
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
        _run_suite(cmd, content_dir, run_env, inputs["suite_timeout"])
        if inputs["generate_html"] and not os.path.isfile(os.path.join(content_dir, HTML_REPORT)):
            raise SetupError("test_dependencies", f"Expected HTML report was not generated: {HTML_REPORT}")
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    try:
        main(sys.argv[1], sys.argv[2])
    except SetupError as exc:
        print(f"HGP_SETUP_ERROR={exc.stage}", flush=True)
        print(f"{exc.stage}: {exc}", flush=True)
        sys.exit(2)
    except Exception as exc:
        print("HGP_JOB_ERROR", flush=True)
        print(repr(exc), flush=True)
        sys.exit(3)

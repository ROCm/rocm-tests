# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""ROCm torch wheel setup shared by the bare-metal wheel jobs.

Stdlib only; the jobs import it on the GPU host from this directory. It owns
what every wheel job repeats: the ROCm version and GPU arch of the host, index
selection, a CPython 3.12 venv, torch wheel selection, the ``torch`` +
``rocm[devel]`` install and ``rocm_sdk`` activation. Test dependencies, the
run and the verdict stay in each job.

The ROCm version is ``INSTALLED_VERSION`` from ``/etc/rocm_metadata.conf``;
a missing or invalid file is a setup error unless ``ROCM_TEST_ROCM_VERSION``
is set. ``ROCM_TEST_ROCM_VERSION``, ``ROCM_TEST_GPU_ARCH``,
``ROCM_TEST_TORCH_SERIES``, ``ROCM_TEST_TORCH_INDEX_URL``,
``ROCM_TEST_ROCM_INDEX_URL`` and ``PYTHON312_TARBALL_URL`` override the
defaults.

Failures raise ``SetupError`` carrying the setup stage name. ``context`` holds
the selected wheel inputs for error messages.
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
import threading
import time
import urllib.request

PYPI_INDEX = "https://pypi.org/simple"
PYTHON312_TARBALL = (
    "https://github.com/astral-sh/python-build-standalone/releases/download/"
    "20261003/cpython-3.12.15+20261003-{arch}-unknown-linux-gnu-install_only.tar.gz"
)
DEFAULT_TORCH_SERIES = "2.14"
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
_setup_budget_s: float | None = None
context = ""


class SetupError(Exception):
    def __init__(self, stage: str, message: str) -> None:
        super().__init__(message)
        self.stage = stage


def set_context(inputs: dict, **extra: str) -> str:
    global context
    fields = {key: inputs[key] for key in ("rocm_version", "gpu_arch", "torch_series", "index_url", "rocm_index_url")}
    context = ", ".join(f"{key}={value}" for key, value in {**fields, **extra}.items())
    return context


def set_setup_budget(minutes: float) -> None:
    """Setup commands share ``minutes`` from job start; 0 or less means no cap."""
    global _setup_budget_s
    _setup_budget_s = minutes * 60 if minutes > 0 else None


def setup_timeout() -> float | None:
    """What is left of the setup budget, or None when there is no cap or it is spent."""
    if _setup_budget_s is None:
        return None
    remaining = _setup_budget_s - (time.monotonic() - JOB_START)
    return remaining if remaining > 0 else None


def run(cmd: list[str], timeout: float | None = None, **kwargs) -> subprocess.CompletedProcess[str]:
    print("+ " + " ".join(cmd), flush=True)
    limit = timeout if timeout is not None else setup_timeout()
    try:
        return subprocess.run(
            cmd, check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=limit, **kwargs
        )
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else exc.stdout or ""
        return subprocess.CompletedProcess(cmd, -9, f"{output}\ntimed out after {limit:.0f} s")


def tail(text: str, lines: int = 25) -> str:
    return "\n".join((text or "").strip().splitlines()[-lines:])


def check(stage: str, cmd: list[str], message: str, with_context: bool = False, **kwargs) -> str:
    proc = run(cmd, **kwargs)
    if proc.returncode != 0:
        label = f"{message} ({context}):" if with_context else message
        raise SetupError(stage, f"{label}\n{tail(proc.stdout)}")
    return proc.stdout or ""


def _run_or_raise(cmd: list[str], message: str) -> str:
    """For the venv and SDK helpers: RuntimeError with the full output after ``message: ``."""
    proc = run(cmd)
    if proc.returncode != 0:
        detail = (proc.stdout or "").strip()
        raise RuntimeError(f"{message}: {detail}" if detail else message)
    return proc.stdout or ""


def last_json(text: str) -> dict | None:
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


def installed_rocm_version() -> str:
    """``INSTALLED_VERSION`` from the metadata file; "" when it is missing or fails validation."""
    parser = configparser.ConfigParser()
    parser.optionxform = str
    try:
        if not parser.read(METADATA_FILE):
            return ""
    except configparser.Error:
        return ""
    data = dict(parser.defaults())
    if not data:
        return ""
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


def index_urls(rocm_version: str) -> tuple[str, str]:
    """``(framework_index, sdk_index)``: prerelease host for RC builds, nightly otherwise."""
    host = "https://rc.repo.amd.com" if "rc" in rocm_version.lower() else "https://nightly.repo.amd.com"
    return f"{host}/rocm/pytorch/whl-next/", f"{host}/rocm/whl-next/"


def resolve_wheel_inputs(rocm_dir: str, metadata_name: str = "ROCm metadata") -> dict:
    """ROCm version, GPU arch from ``rocm_dir``, torch series and both index URLs (stage ``resolve_inputs``)."""
    rocm_version = os.environ.get("ROCM_TEST_ROCM_VERSION") or installed_rocm_version()
    if not rocm_version:
        raise SetupError(
            "resolve_inputs", f"Could not read INSTALLED_VERSION from {metadata_name}; set ROCM_TEST_ROCM_VERSION."
        )
    rocm_version = normalize_rocm_version(rocm_version)

    gpu_arch = os.environ.get("ROCM_TEST_GPU_ARCH", "")
    if not gpu_arch:
        enumerator = os.path.join(rocm_dir, "bin", "rocm_agent_enumerator")
        lines = (run([enumerator]).stdout or "").strip().splitlines() if os.path.isfile(enumerator) else []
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

    return {
        "rocm_version": rocm_version,
        "gpu_arch": gpu_arch,
        "torch_series": os.environ.get("ROCM_TEST_TORCH_SERIES") or DEFAULT_TORCH_SERIES,
        "index_url": index_url,
        "rocm_index_url": rocm_index_url,
    }


def _host_python312() -> str | None:
    python = shutil.which("python3.12")
    if not python:
        return None
    version = run([python, "--version"], timeout=PROBE_TIMEOUT)
    if version.returncode != 0 or "Python 3.12." not in (version.stdout or ""):
        return None
    return python if run([python, "-c", "import venv, ensurepip"], timeout=PROBE_TIMEOUT).returncode == 0 else None


def extract_tarball(tarball: str, dest: str) -> None:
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
    shutil.rmtree(extract, ignore_errors=True)
    try:
        with urllib.request.urlopen(url, timeout=300) as response, open(tarball, "wb") as out:
            shutil.copyfileobj(response, out)
        extract_tarball(tarball, extract)
    except Exception as error:
        raise RuntimeError(f"Failed to download/extract standalone CPython 3.12 from {url}: {error}") from error
    python = os.path.join(extract, "python", "bin", "python3.12")
    version = run([python, "--version"], timeout=PROBE_TIMEOUT) if os.path.isfile(python) else None
    output = (version.stdout or "").strip() if version else ""
    if version is None or version.returncode != 0 or "Python 3.12." not in output:
        raise RuntimeError(
            f"Standalone CPython from {url} is not Python 3.12 ({python} --version: {output or 'no output'})"
        )
    return python


def _make_venv(python312: str, venv_dir: str) -> tuple[str | None, str]:
    shutil.rmtree(venv_dir, ignore_errors=True)
    proc = run([python312, "-m", "venv", venv_dir])
    if proc.returncode != 0:
        return None, (proc.stdout or "").strip()
    venv_python = os.path.join(venv_dir, "bin", "python")
    probe = run([venv_python, "-c", "import sys; print(sys.version)"], timeout=PROBE_TIMEOUT)
    output = (probe.stdout or "").strip()
    return (venv_python if probe.returncode == 0 and "3.12." in output else None), output


def create_venv(venv_dir: str) -> str:
    """Host python3.12 venv, else a standalone CPython 3.12; never the host python3."""
    try:
        python312 = _host_python312()
        venv_python = _make_venv(python312, venv_dir)[0] if python312 else None
        if venv_python is None:
            python312 = _standalone_python312(os.path.dirname(venv_dir))
            venv_python, output = _make_venv(python312, venv_dir)
            if venv_python is None:
                raise RuntimeError(f"Failed to create venv at {venv_dir} with {python312}: {output or 'no output'}")
        _run_or_raise(
            [venv_python, "-m", "pip", "install", "-q", "-U", "pip", "setuptools", "wheel"],
            "Failed to bootstrap pip/setuptools/wheel in venv",
        )
    except RuntimeError as error:
        raise SetupError("create_venv", str(error)) from error
    return venv_python


def _available_versions(venv_python: str, package: str, index_url: str) -> list[str]:
    proc = run([venv_python, "-m", "pip", "index", "versions", package, "--index-url", index_url, "--pre"])
    output = proc.stdout or ""
    if proc.returncode != 0 or "No matching distribution found" in output:
        return []
    line = next((item for item in output.splitlines() if item.strip().startswith("Available versions:")), "")
    return [version.strip() for version in line.split(":", 1)[-1].split(",") if version.strip()]


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version.split("+", 1)[0]))


def select_torch(venv_python: str, inputs: dict) -> str:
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
    set_context(inputs)
    suffix = re.escape(inputs["rocm_version"])
    matches = [v for v in versions if re.search(rf"\+rocm{suffix}$", v) and v.startswith(f"{series}.")]
    if not matches:
        raise SetupError(
            "wheel_select",
            f"No torch {series}.x wheel matching +rocm{inputs['rocm_version']} at {inputs['index_url']} ({context})",
        )
    return max(matches, key=_version_key)


def install_wheels(venv_python: str, inputs: dict, torch_version: str, with_context: bool = False) -> None:
    gpu_arch = inputs["gpu_arch"]
    check(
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
        with_context,
    )
    check(
        "wheel_install",
        [venv_python, "-m", "pip", "check"],
        "pip check failed after wheel installation",
        with_context,
    )


def _ensure_linker_names(lib_dir: str) -> None:
    """``libfoo.so`` -> ``libfoo.so.N`` when only the versioned soname ships."""
    for versioned in glob.glob(os.path.join(lib_dir, "lib*.so.*")):
        linker = versioned.split(".so.", 1)[0] + ".so"
        if not os.path.exists(linker):
            with contextlib.suppress(OSError):
                os.symlink(os.path.basename(versioned), linker)


def activate_rocm_sdk(venv_python: str) -> dict[str, str]:
    """``rocm_sdk init`` and the env later commands need; ROCm comes from the venv SDK, not the host."""
    try:
        _run_or_raise([venv_python, "-m", "rocm_sdk", "init", "--quiet"], "rocm_sdk init failed")
        rocm_path = _run_or_raise([venv_python, "-m", "rocm_sdk", "path", "--root"], "rocm_sdk path --root failed")
        rocm_path = rocm_path.strip()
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
        raise SetupError("rocm_sdk", f"{error} ({context})") from error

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


def stream_run(cmd: list[str], cwd: str, env: dict[str, str], timeout: float | None, marker: str) -> None:
    """Stream the run output between ``<marker>_RUN_BEGIN``/``_RUN_END``; on timeout kill its process group.

    Ends with ``<marker>_RUN_EXIT=<code>`` or ``<marker>_RUN_TIMEOUT=<seconds>``.
    """
    print(f"{marker}_RUN_BEGIN", flush=True)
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
        print(f"\n{marker}_RUN_END", flush=True)
        print(f"{marker}_RUN_TIMEOUT={timeout:.0f}", flush=True)
        return
    reader.join()
    print(f"\n{marker}_RUN_END", flush=True)
    print(f"{marker}_RUN_EXIT={exit_code}", flush=True)

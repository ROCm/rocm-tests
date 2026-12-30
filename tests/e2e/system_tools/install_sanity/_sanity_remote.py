# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Target-side helper for the ROCm tarball and pip install sanity tests.

Runs on the GPU node with the Python standard library only::

    python3 - install-tar INDEX_URL VERSION_FILTER WORKDIR
    python3 - install-pip INDEX_URL VERSION_FILTER WORKDIR
    python3 - sanity CHANNEL PREFIX ROCM_VERSION SIBLINGS

Each command prints one ``INSTALL_SANITY_JSON=<json>`` line.

``install-tar`` picks the newest multi-arch tarball on the index whose name
contains VERSION_FILTER, downloads and extracts it (plus its ``-tests-``
companion when the index has one) into WORKDIR, and checks the layout.
``install-pip`` installs the newest ``rocm`` build whose version starts with
VERSION_FILTER, plus every device wheel on the index, into a venv in WORKDIR.
``sanity`` checks every tracked binary under PREFIX (present, version probe
output, sample commands), then reports without judging how the amdsmi Python
module is packaged. CHANNEL is ``tar`` or ``whl``; for ``whl``, SIBLINGS
(``venv`` or ``prefix``) picks how the sibling ``_rocm_*`` wheel trees that
complete the SDK are found.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen

RESULT_TAG = "INSTALL_SANITY_JSON="

_USER_AGENT = "Mozilla/5.0 (compatible; rocm-tests)"
_FETCH_RETRIES = 3
_CMD_TIMEOUT = 30
_LOADER_ERROR = "error while loading shared libraries"
# Both tarballs share this budget; conftest gives the whole install 3600 s.
_DOWNLOAD_BUDGET_S = 3000
# Free space needed in the work dir, as a multiple of the compressed size:
# the tarballs stay on disk and the tree extracts to about twice their size.
_DISK_FACTOR = 3

_MULTIARCH_RE = re.compile(r"therock-dist-linux-multiarch.*\.tar\.gz$", re.IGNORECASE)
_TESTS_TOKEN = "-multiarch-tests-"
_BUILD_ID_RE = re.compile(r"(\d+\.\d+\.\d+(?:a\d+|rc\d+))")
_LDD_NOT_FOUND_RE = re.compile(r"^\s*(\S+)\s*=>\s*not found", re.MULTILINE)

# Libraries the extracted tree must ship under lib/.
EXPECTED_LIBS = (
    "libamdhip64.so",
    "libhsa-runtime64.so",
    "librocblas.so",
    "librocfft.so",
    "librocsolver.so",
    "librocsparse.so",
    "libhipblas.so",
    "libhipblaslt.so",
    "libhipsparse.so",
    "libhipsparselt.so",
    "libhipfft.so",
    "libhiprand.so",
    "librocrand.so",
    "librccl.so",
    "libMIOpen.so",
    "libamd_comgr.so",
    "librocprofiler-register.so",
    "librocprofiler-sdk.so",
)

# Binaries the extracted tree must ship: (name, until MAJOR.MINOR exclusive).
EXPECTED_BINS = (
    ("rocm-smi", "10.0"),
    ("amd-smi", None),
    ("rocminfo", None),
    ("rocm_agent_enumerator", None),
    ("hipcc", None),
    ("hipconfig", None),
    ("hipify-clang", None),
    ("amdclang", None),
    ("amdclang++", None),
    ("amdflang", None),
    ("rocprofv3", None),
    ("rocprofv3-avail", None),
)

_GPU = True

# name: (version argv, ((sample argv, requires GPU), ...), until MAJOR.MINOR exclusive)
BINARIES = {
    "rocm-smi": (
        ("rocm-smi", "--version"),
        ((("rocm-smi", "--help"), False), (("rocm-smi", "--showid"), _GPU), (("rocm-smi", "--showproductname"), _GPU)),
        "10.0",
    ),
    "rocminfo": (("rocminfo", "--version"), ((("rocminfo",), _GPU),), None),
    "rocm_agent_enumerator": (("rocm_agent_enumerator", "--help"), ((("rocm_agent_enumerator",), _GPU),), None),
    "amd-smi": (
        ("amd-smi", "version"),
        ((("amd-smi", "--help"), _GPU), (("amd-smi", "static"), _GPU), (("amd-smi", "list"), _GPU)),
        None,
    ),
    "clinfo": (("clinfo", "--version"), ((("clinfo", "-l"), _GPU),), None),
    "hipcc": (("hipcc", "--version"), ((("hipcc", "--help"), False),), None),
    "hipconfig": (
        ("hipconfig", "--version"),
        (
            (("hipconfig", "--platform"), False),
            (("hipconfig", "--rocmpath"), False),
            (("hipconfig", "--cpp_config"), False),
        ),
        None,
    ),
    "hipify-clang": (("hipify-clang", "--version"), ((("hipify-clang", "--help"), False),), None),
    "hipify-perl": (("hipify-perl", "--version"), ((("hipify-perl", "--help"), False),), None),
    "amdclang": (
        ("amdclang", "--version"),
        ((("amdclang", "--help"), False), (("amdclang", "-print-resource-dir"), False)),
        None,
    ),
    "amdclang++": (("amdclang++", "--version"), ((("amdclang++", "--help"), False),), None),
    "amdflang": (("amdflang", "--version"), ((("amdflang", "--help"), False),), None),
    "rocprofv3": (("rocprofv3", "--version"), ((("rocprofv3", "--help"), False),), None),
    "rocprofv3-avail": (("rocprofv3-avail", "--help"), ((("rocprofv3-avail", "info"), _GPU),), None),
    "rocprof-compute": (("rocprof-compute", "--version"), ((("rocprof-compute", "--help"), False),), None),
    "rocprof-sys-avail": (("rocprof-sys-avail", "--version"), ((("rocprof-sys-avail", "--help"), False),), None),
    "rocprof-sys-causal": (("rocprof-sys-causal", "--version"), ((("rocprof-sys-causal", "--help"), False),), None),
    "rocprof-sys-instrument": (
        ("rocprof-sys-instrument", "--version"),
        ((("rocprof-sys-instrument", "--help"), False),),
        None,
    ),
    "rocprof-sys-run": (("rocprof-sys-run", "--version"), ((("rocprof-sys-run", "--help"), False),), None),
    "rocprof-sys-sample": (("rocprof-sys-sample", "--version"), ((("rocprof-sys-sample", "--help"), False),), None),
    "rocgdb": (("rocgdb", "--version"), ((("rocgdb", "--help"), False),), None),
    "rdci": (("rdci", "--version"), (), None),
    "rocfft-bench": (("rocfft-bench", "--version"), ((("rocfft-bench", "--help"), False),), None),
    "rocblas-bench": (("rocblas-bench", "--help"), ((("rocblas-bench", "--help"), False),), None),
    "amdclang-cl": (("amdclang-cl", "--version"), ((("amdclang-cl", "-help"), False),), None),
    "amdclang-cpp": (("amdclang-cpp", "--version"), ((("amdclang-cpp", "--help"), False),), None),
    "amdlld": (
        ("amdlld", "-flavor", "gnu", "--version"),
        ((("amdlld", "-flavor", "gnu", "--version"), False),),
        None,
    ),
    "offload-arch": (
        ("offload-arch", "--version"),
        ((("offload-arch", "--help"), False), (("offload-arch",), _GPU)),
        None,
    ),
    "flatc": (("flatc", "--version"), ((("flatc", "--help"), False),), None),
    "roccoremerge": (("roccoremerge", "--version"), ((("roccoremerge", "--help"), False),), None),
    "rocprof-attach": (("rocprof-attach", "--help"), ((("rocprof-attach", "--help"), False),), None),
    "rocprof-sys-attach": (("rocprof-sys-attach", "--help"), ((("rocprof-sys-attach", "--help"), False),), None),
    "hipblas-bench": (("hipblas-bench", "--help"), ((("hipblas-bench", "--help"), False),), None),
    "hipblaslt-bench": (("hipblaslt-bench", "--help"), ((("hipblaslt-bench", "--help"), False),), None),
    "rocsparse-bench": (("rocsparse-bench", "--help"), ((("rocsparse-bench", "--help"), False),), None),
    "rocsolver-bench": (("rocsolver-bench", "--help"), ((("rocsolver-bench", "--help"), False),), None),
}

# An empty "git revision/commit/hash/sha:" field in version output fails the binary.
_EMPTY_GIT_VERSION_RE = re.compile(r"(?im)^.*\bgit[ \t_-]*(?:revision|commit|hash|sha)\b[ \t]*:[ \t]*(?:\r?\n|$)")
_EMPTY_GIT_VERSION_MSG = "printed git revision/commit/hash must carry a value"

# Owning component per binary; unlisted binaries are "uncategorised".
COMPONENTS = {
    "rocm-smi": "base",
    "rocminfo": "base",
    "rocm_agent_enumerator": "base",
    "amd-smi": "base",
    "clinfo": "base",
    "hipcc": "core-hip",
    "hipconfig": "core-hip",
    "hipify-clang": "hipify",
    "hipify-perl": "hipify",
    "amdclang": "amd-llvm",
    "amdclang++": "amd-llvm",
    "amdflang": "amd-llvm",
    "amdlld": "amd-llvm",
    "offload-arch": "amd-llvm",
    "rocprofv3": "support",
    "rocprof-attach": "support",
    "rocprofv3-avail": "rocprofiler-sdk",
    "rocprof-compute": "rocprofiler-compute",
    "rocprof-sys-avail": "rocprofiler-systems",
    "rocprof-sys-causal": "rocprofiler-systems",
    "rocprof-sys-instrument": "rocprofiler-systems",
    "rocprof-sys-run": "rocprofiler-systems",
    "rocprof-sys-sample": "rocprofiler-systems",
    "rocgdb": "rocgdb",
    "rdci": "rdc",
    "rocfft-bench": "fft",
    "rocblas-bench": "blas",
    "hipblas-bench": "blas",
    "hipblaslt-bench": "blas",
    "rocsparse-bench": "sparse",
    "rocsolver-bench": "solver",
    "flatc": "flatbuffers",
}

# Wheels are built without the test component, RDC and the bundled FFTW, so
# these binaries are absent by design: reported SKIP, not MISSING.
_WHL_ABSENT_COMPONENTS = frozenset({"rdc", "fftw3"})
_WHL_ABSENT_BIN_RES = tuple(
    re.compile(p)
    for p in (
        r"-test$",
        r"-bench$",
        r"_test$",
        r"_tests$",
        r"-tests$",
        r"_gtest$",
        r"UnitTests$",
        r"^hipdnn_sample_",
        r"^rocrtst",
    )
)

_VERSION_FILES = (".info/version", ".info/version-dev", ".info/version-utils")
_VERSION_GLOBS = ("core-*/.info/version", "core-*/.info/version-dev")

# Tracked binaries resolve against the prefix's own bin dirs only.
_PREFIX_PATH_KEY = "ROCM_INSTALL_SANITY_PREFIX_PATH"
_ICD_LIB_DIRS = ("lib/opencl", "lib64/opencl", "lib", "lib64")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

_SCRATCH: dict[str, str] = {}


def _emit(payload: dict) -> None:
    print(RESULT_TAG + json.dumps(payload), flush=True)


def _scratch_dir(key: str) -> str:
    if key not in _SCRATCH or not os.path.isdir(_SCRATCH[key]):
        _SCRATCH[key] = tempfile.mkdtemp(prefix=f"rocm_install_sanity_{key}_")
    return _SCRATCH[key]


def _cleanup_scratch() -> None:
    for path in _SCRATCH.values():
        shutil.rmtree(path, ignore_errors=True)


def parse_mm(version: str | None) -> tuple[int, int] | None:
    if not version:
        return None
    nums = [int(p) for p in re.split(r"[^0-9]+", str(version).strip()) if p]
    if len(nums) >= 2:
        return nums[0], nums[1]
    return (nums[0], 0) if nums else None


def applies(version: str | None, until: str | None) -> bool:
    """``until`` is exclusive; a gated name does not apply when the version is unknown."""
    if not until:
        return True
    mm = parse_mm(version)
    bound = parse_mm(until)
    if mm is None:
        return False
    return bound is None or mm < bound


def _first_line(path: Path) -> str:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return ""
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def detect_rocm_version(prefix: Path) -> str:
    for rel in _VERSION_FILES:
        if (prefix / rel).is_file():
            value = _first_line(prefix / rel)
            if value:
                return value
    for pattern in _VERSION_GLOBS:
        for path in sorted(prefix.glob(pattern), reverse=True):
            value = _first_line(path) if path.is_file() else ""
            if value:
                return value
    return ""


# ---------------------------------------------------------------------------
# install
# ---------------------------------------------------------------------------


def _fetch(url: str, timeout: int = 30) -> bytes:
    last: Exception | None = None
    for attempt in range(1, _FETCH_RETRIES + 1):
        try:
            with urlopen(Request(url, headers={"User-Agent": _USER_AGENT}), timeout=timeout) as resp:
                return resp.read()
        except OSError as exc:
            last = exc
            if attempt < _FETCH_RETRIES:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Failed to fetch {url}: {last}")


def tarball_names(index_url: str) -> list[str]:
    content = _fetch(index_url).decode("utf-8", errors="replace")
    found = re.findall(r'href="([^"]*\.tar\.gz)"', content) or re.findall(r"(\S+\.tar\.gz)", content)
    return sorted(t.strip('"').strip("'") for t in found)


def _build_key(name: str) -> tuple[int, ...] | None:
    match = _BUILD_ID_RE.search(name)
    if not match:
        return None
    parts = re.match(r"(\d+)\.(\d+)\.(\d+)(?:(a|rc)(\d+))?$", match.group(1))
    if not parts:
        return (0, 0, 0, 0, 0)
    major, minor, patch, phase, serial = parts.groups()
    # alpha < rc < release
    rank = {"a": 0, "rc": 1}.get(phase or "", 2)
    return (int(major), int(minor), int(patch), rank, int(serial or 0))


def pick_latest(names: list[str]) -> str | None:
    keyed = [(n, _build_key(n)) for n in names]
    with_ids = [(n, k) for n, k in keyed if k is not None]
    if with_ids:
        return max(with_ids, key=lambda item: item[1])[0]
    return sorted(names)[-1] if names else None


def _download(url: str, dest: Path, max_time: int) -> str:
    """Return an error message, or "" on success."""
    if max_time <= 0:
        return f"no time left in the {_DOWNLOAD_BUDGET_S}s download budget"
    argv = ["curl", "-fsSL", "--connect-timeout", "60", "--max-time", str(max_time), "-o", str(dest), url]
    proc = subprocess.run(argv, capture_output=True, text=True, check=False)
    if proc.returncode == 0:
        return ""
    if proc.returncode == 28:
        return f"curl gave up after {max_time}s: {proc.stderr.strip()[-200:]}"
    try:
        with urlopen(Request(url, headers={"User-Agent": _USER_AGENT}), timeout=120) as resp, open(dest, "wb") as out:
            shutil.copyfileobj(resp, out, 1 << 20)
        return ""
    except OSError as exc:
        return str(exc)


def _content_length(url: str) -> int:
    try:
        with urlopen(Request(url, method="HEAD", headers={"User-Agent": _USER_AGENT}), timeout=30) as resp:
            return int(resp.headers.get("Content-Length") or 0)
    except (OSError, ValueError):
        return 0


def _disk_shortfall(dest: Path, urls: list[str]) -> str:
    """Error when ``dest`` cannot hold the tarballs and their tree; "" otherwise or when a size is unknown."""
    sizes = [_content_length(u) for u in urls]
    if not all(sizes):
        return ""
    need, free = _DISK_FACTOR * sum(sizes), shutil.disk_usage(dest).free
    if free >= need:
        return ""
    return (
        f"Not enough disk space in {dest}: {free / 1e9:.1f} GB free, need about {need / 1e9:.1f} GB "
        f"({_DISK_FACTOR}x the {sum(sizes) / 1e9:.1f} GB of tarballs)"
    )


def _extract(tarball: Path, dest: Path) -> str:
    proc = subprocess.run(["tar", "xzf", str(tarball), "-C", str(dest)], capture_output=True, text=True, check=False)
    return "" if proc.returncode == 0 else (proc.stderr.strip() or f"tar exit {proc.returncode}")


def find_rocm_prefix(root: Path, max_depth: int = 5) -> Path | None:
    for candidate in (root, root / "opt" / "rocm", root / "rocm"):
        if (candidate / "lib").is_dir():
            return candidate
    for dirpath, dirs, _files in os.walk(root, topdown=True):
        here = Path(dirpath)
        depth = len(here.relative_to(root).parts)
        if depth > max_depth:
            dirs.clear()
            continue
        if (here / "lib" / "rocblas").is_dir() or (here / "lib" / "librocblas.so").exists():
            return here
        if depth >= max_depth:
            dirs.clear()
    return None


def _binary_names(prefix: Path) -> set[str]:
    names: set[str] = set()
    for sub in ("bin", "sbin", "libexec"):
        base = prefix / sub
        if base.is_dir():
            names.update(p.name for p in base.iterdir() if p.is_file() and os.access(p, os.X_OK) and not p.suffix)
    return names


def check_layout(root: Path) -> dict:
    result: dict = {"prefix": "", "rocm_version": "", "errors": []}
    prefix = find_rocm_prefix(root)
    if not prefix:
        result["errors"].append(f"No ROCm prefix (lib/rocblas) under {root}")
        return result
    result["prefix"] = str(prefix)
    version = detect_rocm_version(prefix)
    result["rocm_version"] = version
    lib_dir = prefix / "lib"
    haystack = " ".join(p.name for p in lib_dir.glob("lib*.so*")) if lib_dir.is_dir() else ""
    for lib in EXPECTED_LIBS:
        if lib not in haystack:
            result["errors"].append(f"Missing library {lib} under {lib_dir}")
    present = _binary_names(prefix)
    for name, until in EXPECTED_BINS:
        if applies(version or None, until) and name not in present:
            result["errors"].append(f"Missing binary {name} under {prefix}/bin|sbin|libexec")
    return result


def cmd_install_tar(index_url: str, version_filter: str, workdir: str) -> dict:
    result: dict = {
        "index_url": index_url,
        "version_filter": version_filter,
        "url": "",
        "companion": "",
        "download_ok": False,
        "extract_ok": False,
        "layout_ok": False,
        "prefix": "",
        "rocm_version": "",
        "errors": [],
    }
    try:
        names = tarball_names(index_url)
    except RuntimeError as exc:
        result["errors"].append(f"index fetch failed: {exc}")
        return result
    pool = [n for n in names if version_filter in n] if version_filter else names
    matches = [n for n in pool if _MULTIARCH_RE.search(n) and _TESTS_TOKEN not in Path(n).name]
    pick = pick_latest(matches)
    if not pick:
        result["errors"].append(f"No multi-arch tarball matching {version_filter!r} on {index_url}")
        return result
    base = index_url.rstrip("/")
    url = f"{base}/{pick}"
    result["url"] = url
    main_name = url.rsplit("/", 1)[-1]
    if "-multiarch-" in main_name:
        companion = main_name.replace("-multiarch-", _TESTS_TOKEN, 1)
        if companion in names:
            result["companion"] = f"{base}/{companion}"

    dest = Path(workdir)
    dest.mkdir(parents=True, exist_ok=True)
    err = _disk_shortfall(dest, [u for u in (url, result["companion"]) if u])
    if err:
        result["errors"].append(err)
        return result
    deadline = time.monotonic() + _DOWNLOAD_BUDGET_S
    tarball = dest / main_name
    err = _download(url, tarball, int(deadline - time.monotonic()))
    if err:
        result["errors"].append(f"Download failed: {err}")
        return result
    result["download_ok"] = True
    err = _extract(tarball, dest)
    if err:
        result["errors"].append(f"Extract failed: {err}")
        return result
    result["extract_ok"] = True
    if result["companion"]:
        overlay = dest / result["companion"].rsplit("/", 1)[-1]
        err = _download(result["companion"], overlay, int(deadline - time.monotonic())) or _extract(overlay, dest)
        if err:
            result["errors"].append(f"overlay failed ({overlay.name}): {err}")
            result["extract_ok"] = False

    layout = check_layout(dest)
    result["prefix"] = layout["prefix"]
    result["rocm_version"] = layout["rocm_version"]
    result["errors"].extend(layout["errors"])
    result["layout_ok"] = not layout["errors"]
    return result


# ---------------------------------------------------------------------------
# install-pip
# ---------------------------------------------------------------------------

PYPI_EXTRA_INDEX = "https://pypi.org/simple"
PIP_PACKAGE = "rocm[libraries,devel,profiler]"
_DEVICE_PKG_RE = re.compile(r"rocm-sdk-device-(gfx[a-z0-9]+)", re.IGNORECASE)
_SDIST_VERSION_RE = re.compile(r"rocm-(\d+\.\d+\.\d+(?:a\d+|rc\d+))\.tar\.gz")


def _run_cmd(argv: list[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(argv, capture_output=True, text=True, check=False)
    except OSError as exc:
        return subprocess.CompletedProcess(argv, 127, "", str(exc))


def device_tags(index_url: str) -> list[str]:
    content = _fetch(index_url.rstrip("/") + "/").decode("utf-8", errors="replace")
    return sorted({m.group(1).lower() for m in _DEVICE_PKG_RE.finditer(content)})


def _version_key(version: str) -> tuple[int, ...]:
    match = re.match(r"(\d+)\.(\d+)\.(\d+)(?:(a|rc)(\d+))?$", version.strip())
    if not match:
        return (0, 0, 0, 0, 0)
    major, minor, patch, phase, serial = match.groups()
    return (int(major), int(minor), int(patch), {"a": 0, "rc": 1}.get(phase or "", 2), int(serial or 0))


def pip_build_version(index_url: str, version_filter: str) -> str | None:
    """Newest ``rocm`` sdist version; the filter is anchored at the start of the version."""
    content = _fetch(f"{index_url.rstrip('/')}/rocm/").decode("utf-8", errors="replace")
    versions = _SDIST_VERSION_RE.findall(content)
    if version_filter:
        versions = [v for v in versions if v.startswith(version_filter)]
    return max(versions, key=_version_key) if versions else None


def _venv_runs(python: Path) -> bool:
    return python.exists() and _run_cmd([str(python), "-c", "import encodings"]).returncode == 0


def _venv_pip_works(python: Path) -> bool:
    return python.exists() and _run_cmd([str(python), "-m", "pip", "--version"]).returncode == 0


def make_venv(venv: Path) -> tuple[list[str] | None, str]:
    """Create a venv with a working pip; ``(pip argv, "")`` or ``(None, error)``."""
    python = venv / "bin" / "python"
    # The real interpreter, so a symlinked standalone Python still finds its stdlib.
    proc = _run_cmd([os.path.realpath(sys.executable), "-m", "venv", str(venv)])
    if not _venv_runs(python):
        return None, f"venv creation failed: {(proc.stderr or proc.stdout).strip()}"
    if not _venv_pip_works(python):
        _run_cmd([str(python), "-m", "ensurepip", "--upgrade", "--default-pip"])
    if not _venv_pip_works(python):
        try:
            get_pip = venv / "get-pip.py"
            get_pip.write_bytes(_fetch("https://bootstrap.pypa.io/get-pip.py"))
            _run_cmd([str(python), str(get_pip)])
        except RuntimeError as exc:
            return None, f"pip bootstrap failed (ensurepip + get-pip): {exc}"
    if not _venv_pip_works(python):
        return None, "pip unavailable in venv after ensurepip and get-pip bootstrap"
    return [str(python), "-m", "pip"], ""


def device_extra_hits(venv: Path, tags: list[str]) -> dict[str, list[str]]:
    """Per tag, site-packages dirs or files whose name mentions it."""
    hits: dict[str, list[str]] = {t: [] for t in tags}
    for dirpath, _dirs, files in os.walk(venv):
        here = Path(dirpath)
        if "site-packages" not in here.parts:
            continue
        for tag in tags:
            if tag in here.name.lower() and str(here) not in hits[tag]:
                hits[tag].append(str(here))
            for fname in files:
                if tag in fname.lower() and str(here / fname) not in hits[tag]:
                    hits[tag].append(str(here / fname))
    return hits


def _populated(path: Path) -> bool:
    return any(d.is_dir() and any(d.iterdir()) for d in (path / "bin", path / "lib"))


def venv_rocm_root(venv: Path) -> Path | None:
    """The unified ROCm tree: ``rocm-sdk path --root``, else the devel/core wheel dir."""
    rocm_sdk = venv / "bin" / "rocm-sdk"
    if rocm_sdk.is_file():
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            proc = subprocess.run(
                [str(rocm_sdk), "path", "--root"], capture_output=True, text=True, timeout=60, check=False
            )
            root = Path((proc.stdout or "").strip())
            if proc.returncode == 0 and root.is_dir() and _populated(root):
                return root
    site_dirs = list(venv.rglob("site-packages"))
    for site in site_dirs:
        for name in ("_rocm_sdk_devel", "_rocm_sdk_core"):
            for cand in (site / name, site / name / "rocm"):
                if cand.is_dir() and _populated(cand):
                    return cand
    for site in site_dirs:
        for cand in [*site.glob("_rocm_sdk_*"), *site.glob("_rocm_sdk_*/rocm")]:
            if cand.is_dir() and _populated(cand):
                return cand
    return None


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    widths = [max([len(h)] + [len(str(r[i])) for r in rows]) for i, h in enumerate(headers)]
    lines = [" | ".join(h.ljust(widths[i]) for i, h in enumerate(headers))]
    lines.append("-+-".join("-" * w for w in widths))
    lines += [" | ".join(str(r[i]).ljust(widths[i]) for i in range(len(headers))) for r in rows]
    return lines


def _check_devices(pip: list[str], venv: Path, tags: list[str], device_ok: bool, result: dict) -> list[list[str]]:
    """Per device wheel: installed per pip and present under site-packages; sets ``layout_ok``."""
    hits = device_extra_hits(venv, tags)
    result["pip_extra_hits"] = {k: len(v) for k, v in hits.items()}
    rows, layout_errors, show_blocks = [], [], []
    for tag in tags:
        pkg = f"rocm-sdk-device-{tag}"
        shown = _run_cmd([*pip, "show", pkg])
        if shown.returncode == 0:
            show_blocks.append(f"{'=' * 70}\n# {pkg}\n{'=' * 70}\n{shown.stdout.rstrip()}\n")
        installed = device_ok and shown.returncode == 0
        on_disk = bool(hits[tag])
        result["device_installs"][tag] = installed
        rows.append(
            [
                tag,
                pkg,
                "OK" if installed else "MISSING",
                "OK" if on_disk else "MISSING",
                hits[tag][0][:80] if on_disk else "",
            ]
        )
        if not installed:
            layout_errors.append(f"pip package not installed: {pkg}")
        if not on_disk:
            layout_errors.append(f"No site-packages path mentioning {tag} after multi-arch pip install")
    if show_blocks:
        result["files"]["pip_show_devices.txt"] = (
            f"# `pip show` for {len(show_blocks)} device-extra packages (build {result['build_version']})\n\n"
            + "\n".join(show_blocks)
        )
    result["errors"].extend(layout_errors)
    result["layout_ok"] = not layout_errors and result["device_extras_ok"]
    return rows


def cmd_install_pip(index_url: str, version_filter: str, workdir: str) -> dict:
    venv = Path(workdir) / "venv"
    result: dict = {
        "index_url": index_url,
        "version_filter": version_filter,
        "package": PIP_PACKAGE,
        "venv": str(venv),
        "device_extra_tags": [],
        "build_version": "",
        "install_ok": False,
        "device_extras_ok": False,
        "layout_ok": False,
        "device_installs": {},
        "pip_extra_hits": {},
        "prefix": "",
        "errors": [],
        "files": {},
    }
    try:
        tags = device_tags(index_url)
        if not tags:
            result["errors"].append(f"No rocm-sdk-device-gfx* packages on index {index_url}")
            return _finish_pip(result)
        result["device_extra_tags"] = tags
        build = pip_build_version(index_url, version_filter)
    except RuntimeError as exc:
        result["errors"].append(f"index fetch failed: {exc}")
        return _finish_pip(result)
    if not build:
        result["errors"].append(f"No rocm sdist on index matching filter {version_filter!r}")
        return _finish_pip(result)
    result["build_version"] = build

    pip, err = make_venv(venv)
    if pip is None:
        result["errors"].append(err)
        return _finish_pip(result)
    _run_cmd([*pip, "install", "--upgrade", "pip"])

    def pip_install(specs: list[str], label: str) -> bool:
        proc = _run_cmd([*pip, "install", "--index-url", index_url, "--extra-index-url", PYPI_EXTRA_INDEX, *specs])
        if proc.returncode != 0:
            result["errors"].append(f"{label} pip install failed:\n{proc.stderr}")
            result["files"][f"{label.replace(' ', '_')}_install_error.txt"] = proc.stderr or proc.stdout
        return proc.returncode == 0

    result["install_ok"] = pip_install([f"{PIP_PACKAGE}=={build}"], "rocm base")
    device_pkgs = [f"rocm-sdk-device-{tag}" for tag in tags]
    device_ok = pip_install([f"{pkg}=={build}" for pkg in device_pkgs], f"device extras ({len(device_pkgs)})")
    result["device_extras_ok"] = device_ok and result["install_ok"]

    shown = _run_cmd([*pip, "show", "rocm"])
    if shown.returncode == 0:
        result["files"]["pip_show_rocm.txt"] = shown.stdout
    rows = _check_devices(pip, venv, tags, device_ok, result)
    frozen = _run_cmd([*pip, "freeze"])
    if frozen.returncode == 0:
        result["files"]["pip_freeze.txt"] = frozen.stdout
    gaps = [r[0] for r in rows if "MISSING" in (r[2], r[3])]
    matrix = [
        "=" * 72,
        "Pip multi-arch component matrix",
        f"build: {build}  layout_ok: {result['layout_ok']}",
        "=" * 72,
        "",
        "Per-arch pip device packages:",
        "",
        *_table(["arch", "pip_package", "pip_install", "site_packages", "sample_path"], rows),
        "",
        "Summary - missing:",
        f"  arch tags with gaps: {', '.join(gaps) if gaps else '(none)'}",
        "",
    ]
    result["files"]["arch_component_matrix.txt"] = "\n".join(matrix) + "\n"
    root = venv_rocm_root(venv)
    result["prefix"] = str(root) if root else ""
    return _finish_pip(result)


def _finish_pip(result: dict) -> dict:
    lines = [
        "mode:              pip_multiarch",
        f"index_url:         {result['index_url']}",
        f"version_filter:    {result['version_filter']}",
        f"build_version:     {result['build_version'] or None}",
        f"install_ok:        {result['install_ok']}",
        f"device_extras_ok:  {result['device_extras_ok']}",
        f"layout_ok:         {result['layout_ok']}",
        f"rocm_prefix:       {result['prefix'] or '(unresolved)'}",
        f"device_installs:   {result['device_installs']}",
        f"pip_extra_hits:    {result['pip_extra_hits']}",
    ]
    if result["errors"]:
        lines += ["errors:", *(f"  - {e}" for e in result["errors"])]
    result["files"]["pip_multiarch_report.txt"] = "\n".join(lines) + "\n"
    return result


# ---------------------------------------------------------------------------
# sanity
# ---------------------------------------------------------------------------


def _icd_declaration(icd: Path) -> str:
    try:
        lines = icd.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return next((s for s in (line.strip() for line in lines) if s and not s.startswith("#")), "")


def opencl_driver(roots: list[Path]) -> tuple[str, str]:
    """``(driver, detail)``: the OpenCL driver the tree registers, so clinfo checks it and not the host.

    An entry naming a missing driver still pins to a path inside the tree, so the load fails.
    """
    unresolved: tuple[str, str] | None = None
    for root in roots:
        for icd in sorted((root / "etc/OpenCL/vendors").glob("*.icd")):
            declared = _icd_declaration(icd)
            if not declared:
                continue
            cand = Path(declared)
            if cand.is_absolute():
                if cand.exists():
                    return str(cand), f"{icd} registers {cand}"
            else:
                hit = next((root / d / declared for d in _ICD_LIB_DIRS if (root / d / declared).exists()), None)
                if hit is not None:
                    return str(hit), f"{icd} registers the soname '{declared}', resolved inside the prefix to {hit}"
            if unresolved is None:
                missing = cand if cand.is_absolute() else root / _ICD_LIB_DIRS[0] / declared
                unresolved = (str(missing), f"{icd} registers '{declared}', which does not exist under {root}")
    if unresolved is not None:
        return unresolved
    for root in roots:
        for d in _ICD_LIB_DIRS:
            for hit in sorted((root / d).glob("libamdocl64.so*")):
                return str(hit), f"prefix ships {hit} but no etc/OpenCL/vendors entry registering it"
    return "", (
        "prefix ships no OpenCL driver, so clinfo can only report on the host's "
        "/etc/OpenCL/vendors registry, not on this build"
    )


def build_env(prefix: Path, extra_roots: list[Path]) -> tuple[dict[str, str], str, str]:
    """Child env pointing every ROCm-aware tool at the tree (prefix plus sibling wheel roots)."""
    env = os.environ.copy()
    roots = [prefix, *extra_roots]
    bin_dirs = [str(r / d) for r in roots for d in ("bin", "sbin", "libexec") if (r / d).is_dir()]
    if bin_dirs:
        env["PATH"] = ":".join(bin_dirs + ([env["PATH"]] if env.get("PATH") else []))
        env[_PREFIX_PATH_KEY] = ":".join(bin_dirs)
    ld_dirs = [str(r / d) for r in roots for d in ("lib", "lib64", "lib/opencl") if (r / d).is_dir()]
    for root in roots:
        for pattern in ("lib*/**/rocm_sysdeps/lib", "lib*/llvm/lib", "lib*/llvm/lib64"):
            ld_dirs.extend(str(d) for d in sorted(root.glob(pattern)) if d.is_dir())
    # libomp may sit in a target-triple subdir of the LLVM lib dir.
    for d in list(ld_dirs):
        path = Path(d)
        if "llvm" not in path.parts:
            continue
        try:
            children = sorted(path.iterdir())
        except OSError:
            continue
        ld_dirs.extend(str(sub) for sub in children if sub.is_dir() and any(sub.glob("libomp.so*")))
    ld_dirs = list(dict.fromkeys(ld_dirs))
    if ld_dirs:
        env["LD_LIBRARY_PATH"] = ":".join(ld_dirs + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else []))
    env["ROCM_PATH"] = str(prefix)
    env["HIP_PATH"] = str(prefix)
    env.pop("OCL_ICD_VENDORS", None)
    env.pop("OCL_ICD_FILENAMES", None)
    driver, detail = opencl_driver(roots)
    if driver:
        env["OCL_ICD_VENDORS"] = _scratch_dir("icd_none")
        env["OCL_ICD_FILENAMES"] = driver
    return env, driver, detail


def _clean(text: str) -> str:
    text = _ANSI_RE.sub("", text or "")
    return "".join(ch if (ch.isprintable() or ch == " ") else " " for ch in text)


def _keep_lines(text: str) -> str:
    text = _ANSI_RE.sub("", text or "")
    return "".join(ch if (ch.isprintable() or ch in " \n\t") else " " for ch in text)


def _first_meaningful(text: str) -> str:
    return next((s for s in (_clean(line).strip() for line in (text or "").splitlines()) if s), "")[:240]


def run(argv: list[str], env: dict[str, str], timeout: int = _CMD_TIMEOUT) -> dict:
    try:
        proc = subprocess.Popen(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            env=env,
            cwd=_scratch_dir("cwd"),
            start_new_session=True,
        )
    except OSError as exc:
        return {"rc": -1, "stdout": "", "stderr": str(exc), "timed_out": False}
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        # Kill the whole session: GPU tools fork children that outlive the parent.
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.communicate(timeout=2)
        return {"rc": -1, "stdout": "", "stderr": f"timeout after {timeout}s", "timed_out": True}
    return {
        "rc": proc.returncode,
        "stdout": (out or b"").decode("utf-8", errors="replace"),
        "stderr": (err or b"").decode("utf-8", errors="replace"),
        "timed_out": False,
    }


def _which(name: str, env: dict[str, str]) -> str | None:
    return shutil.which(name, path=env.get(_PREFIX_PATH_KEY) or env.get("PATH"))


def _ldd_missing(binary: str, env: dict[str, str]) -> list[str]:
    """Sonames ``ldd`` reports as not found; empty for static files or when ldd is absent."""
    if not shutil.which("ldd", path=env.get("PATH")):
        return []
    res = run(["ldd", binary], env)
    text = res["stdout"] + "\n" + res["stderr"]
    if "not a dynamic executable" in text:
        return []
    return sorted({m.group(1).strip() for m in _LDD_NOT_FOUND_RE.finditer(text)})


def broken_probe(res: dict) -> str:
    """Why a version probe shows the binary cannot run, or "".

    Usage-error exits (rocfft-bench 106, rocminfo 1) are not failures.
    """
    text = res["stdout"] + "\n" + res["stderr"]
    if res.get("timed_out"):
        return res["stderr"]
    if _LOADER_ERROR in text:
        return next(_clean(line).strip()[:240] for line in text.splitlines() if _LOADER_ERROR in line)
    if res["rc"] < 0 or res["rc"] in (126, 127):
        detail = _first_meaningful(res["stderr"] or res["stdout"])
        return f"exit {res['rc']}" + (f": {detail}" if detail else "")
    return ""


def check_binary(name: str, spec: tuple, env: dict[str, str], has_gpu: bool) -> dict:
    version_argv, samples, _until = spec
    binary = _which(name, env)
    entry: dict = {
        "name": name,
        "path": binary or "",
        "version": "",
        "version_rule_failures": [],
        "version_probe_failure": "",
        "samples": [],
    }
    if not binary:
        entry["status"] = "MISSING"
        return entry
    # Advisory only: never changes the binary's status.
    entry["ldd_missing"] = _ldd_missing(binary, env)

    resolved = _which(version_argv[0], env)
    out = run([resolved or binary, *version_argv[1:]], env)
    entry["version"] = _first_meaningful(out["stdout"] or out["stderr"])
    entry["version_probe_failure"] = broken_probe(out)
    if _EMPTY_GIT_VERSION_RE.search(_keep_lines(out["stdout"] + "\n" + out["stderr"])):
        entry["version_rule_failures"].append(_EMPTY_GIT_VERSION_MSG)

    passed = failed = skipped = 0
    for argv, needs_gpu in samples:
        cmd = " ".join(argv)
        if needs_gpu and not has_gpu:
            entry["samples"].append({"cmd": cmd, "status": "SKIP", "rc": None, "reason": "requires GPU"})
            skipped += 1
            continue
        tool = _which(argv[0], env)
        if tool is None and argv[0] != name:
            entry["samples"].append({"cmd": cmd, "status": "SKIP", "rc": None, "reason": f"{argv[0]!r} not on PATH"})
            skipped += 1
            continue
        resolved_argv = [tool or binary, *argv[1:]]
        res = run(resolved_argv, env)
        ok = res["rc"] == 0
        passed += ok
        failed += not ok
        entry["samples"].append(
            {
                "cmd": " ".join(resolved_argv),
                "status": "PASS" if ok else "FAIL",
                "rc": res["rc"],
                "stdout_head": _clean(res["stdout"])[:240],
                "stderr_head": _clean(res["stderr"])[:240],
            }
        )
    failed += len(entry["version_rule_failures"]) + bool(entry["version_probe_failure"])
    if failed:
        entry["status"] = "FAIL"
    elif passed == 0 and skipped > 0:
        entry["status"] = "SKIP"
    else:
        entry["status"] = "PASS"
    return entry


def _payload(wheel: Path) -> Path | None:
    return next((c for c in (wheel, wheel / "rocm") if (c / "bin").is_dir() or (c / "lib").is_dir()), None)


def sibling_roots(prefix: Path, rule: str) -> list[Path]:
    """Other ``site-packages/_rocm_*`` trees that complete a pip SDK prefix.

    ``venv``: prefix resolved from a fresh venv; siblings sit next to it.
    ``prefix``: a given prefix, which may be a wheel dir or its nested ``rocm`` dir.
    """
    if rule == "venv":
        if prefix.parent.name != "site-packages":
            return []
        return [
            d
            for d in sorted(prefix.parent.glob("_rocm_*"))
            if d.resolve() != prefix.resolve() and ((d / "bin").is_dir() or (d / "lib").is_dir())
        ]
    wheel = next((d for d in (prefix, prefix.parent) if d.name.startswith("_rocm_")), None)
    site = wheel.parent if wheel is not None else prefix.parent
    roots = []
    for sib in sorted(site.glob("_rocm_*")):
        if not sib.is_dir() or sib == wheel:
            continue
        payload = _payload(sib)
        if payload is not None and payload != prefix:
            roots.append(payload)
    return roots


def _whl_expected_absent(name: str) -> bool:
    if COMPONENTS.get(name, "uncategorised") in _WHL_ABSENT_COMPONENTS:
        return True
    return any(p.search(name) for p in _WHL_ABSENT_BIN_RES)


def cmd_sanity(channel: str, prefix_arg: str, rocm_version: str, siblings: str) -> dict:
    """Per-binary check, then the amdsmi packaging checks (report only)."""
    prefix = Path(prefix_arg).resolve()
    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0, "MISSING": 0}
    result: dict = {
        "channel": channel,
        "prefix": str(prefix),
        "extra_roots": [],
        "has_gpu": Path("/dev/kfd").exists(),
        "rocm_version": "",
        "opencl_driver": "",
        "opencl_detail": "",
        "binaries": [],
        "counts": counts,
        "amdsmi_packaging": {},
        "errors": [],
    }
    if not prefix.is_dir():
        result["errors"].append(f"Sanity prefix does not exist or is not a directory: {prefix}")
        return result
    extra = [r.resolve() for r in sibling_roots(prefix, siblings) if r.resolve().is_dir()] if channel == "whl" else []
    result["extra_roots"] = [str(r) for r in extra]
    env, result["opencl_driver"], result["opencl_detail"] = build_env(prefix, extra)
    version = detect_rocm_version(prefix)
    result["rocm_version"] = version
    for name in sorted(BINARIES):
        spec = BINARIES[name]
        if not applies(version or None, spec[2]):
            continue
        entry = check_binary(name, spec, env, result["has_gpu"])
        entry["component"] = COMPONENTS.get(name, "uncategorised")
        if entry["status"] == "MISSING" and channel == "whl" and _whl_expected_absent(name):
            entry["status"] = "SKIP"
            entry["policy_reason"] = "not shipped by the whl channel by design"
        counts[entry["status"]] += 1
        result["binaries"].append(entry)
    result["amdsmi_packaging"] = check_amdsmi_packaging([prefix, *extra], rocm_version)
    return result


# ---------------------------------------------------------------------------
# amdsmi packaging (report only)
# ---------------------------------------------------------------------------

# The module layout and loader checked here arrived in the 10.0 line.
_AMDSMI_MIN_VERSION = (10, 0, 0)
_AMDSMI_SONAME = "libamd_smi.so.27"
_AMDSMI_PROBE = (
    "import amdsmi.amdsmi_wrapper as w;" "print(type(w._libraries['libamd_smi.so']).__name__, '|', w._loaded_lib_path)"
)
_ROCM_VARS = ("ROCM_PATH", "ROCM_HOME")
_ROCM_VARS_SCRUB = (*_ROCM_VARS, "PYTHONPATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "AMDSMI_LIB_OVERRIDE")
_CLI_LIBRARY_RE = re.compile(r"AMDSMI Library version:\s*([^\s|]+)")
_CLI_ROCM_RE = re.compile(r"ROCm version:\s*([^\s|]+)")
# PYTHONVERBOSE prints a source path bare and a cached .pyc path in quotes.
_CODE_OBJECT_RE = re.compile(r"^# code object from '?([^']+?)'?\s*$")
_PYC_MATCH_RE = re.compile(r"^# \S+ matches (\S+)\s*$")
_AMDSMI_FILE_RE = re.compile(r"^/.*/amdsmi/(?:__pycache__/)?[A-Za-z_]\w*(?:\.cpython-\d+)?\.pyc?$")
_LD_LOAD_RE = re.compile(r"(?:calling init:\s*(/\S+)|file=(/\S+)\s+\[\d+\];\s+(?:dynamically loaded|needed) by)")
_TRACKED_LIBS = ("libamd_smi.so", "librocm-core.so")
_VERBOSE_NOISE = ("#", "import ", "Python ", 'Type "help"', "Processing ", "Adding directory", "Skipping ")
_DECOY_INIT = (
    "import os, sys\n"
    "sys.stderr.write('decoy amdsmi imported from %s\\n' % os.path.realpath(__file__))\n"
    "raise SystemExit(0)\n"
)


def _run_plain(argv: list[str], env: dict[str, str] | None = None, timeout: int = 120) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env, check=False)
        return proc.returncode, (proc.stdout or "").strip(), (proc.stderr or "").strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, "", str(exc)


def _within(target: str | Path, roots: list[Path]) -> bool:
    """Path-relative containment; a bare soname is the linker's own lookup, so never inside."""
    path = Path(target)
    if not path.is_absolute():
        return False
    try:
        path = path.resolve()
    except OSError:
        return False
    for root in roots:
        try:
            path.relative_to(root.resolve())
        except (OSError, ValueError):
            continue
        return True
    return False


def _amdsmi_module_dirs(roots: list[Path]) -> list[Path]:
    hits: set[Path] = set()
    for root in roots:
        for pattern in ("share/amd_smi/amdsmi", "*/share/amd_smi/amdsmi", "lib/python3*/*-packages/amdsmi"):
            hits.update(d for d in root.glob(pattern) if (d / "amdsmi_wrapper.py").is_file())
    return sorted(hits)


def _amdsmi_cli(roots: list[Path]) -> Path | None:
    """The CLI as found in the prefix, symlink not followed."""
    for root in roots:
        for pattern in ("bin/amd-smi", "*/bin/amd-smi"):
            for path in root.glob(pattern):
                return path
    return None


def _py_digest(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*.py")):
        try:
            digest.update(path.read_bytes())
        except OSError:
            return "unreadable"
    return digest.hexdigest()[:16]


def _own_amdsmi_versions(roots: list[Path]) -> dict[str, str]:
    """Library and ROCm version as shipped in the prefix, empty when absent."""
    out = {"library": "", "rocm": ""}
    for root in roots:
        for pattern in ("lib/libamd_smi.so.*.*.*", "*/lib/libamd_smi.so.*.*.*"):
            for lib in sorted(root.glob(pattern)):
                match = re.search(r"\.so\.(\d+\.\d+\.\d+)$", lib.name)
                if match and not out["library"]:
                    out["library"] = match.group(1)
        info = root / ".info" / "version"
        if info.is_file() and not out["rocm"]:
            words = info.read_text(errors="replace").split()
            out["rocm"] = words[0] if words else ""
    return out


def _amdsmi_packages(stderr: str) -> list[str]:
    """Directories the loaded amdsmi module files really live in."""
    pkgs: list[str] = []
    for line in stderr.splitlines():
        match = _CODE_OBJECT_RE.match(line) or _PYC_MATCH_RE.match(line)
        if match and _AMDSMI_FILE_RE.match(match.group(1)):
            pkg = os.path.dirname(os.path.realpath(match.group(1)))
            if os.path.basename(pkg) == "__pycache__":
                pkg = os.path.dirname(pkg)
            if pkg not in pkgs:
                pkgs.append(pkg)
    return pkgs


def _tracked_loads(ld_debug: str) -> list[str]:
    libs: list[str] = []
    for match in _LD_LOAD_RE.finditer(ld_debug):
        path = match.group(1) or match.group(2)
        if os.path.basename(path).startswith(_TRACKED_LIBS):
            real = os.path.realpath(path)
            if real not in libs:
                libs.append(real)
    return libs


def _cli_version_run(cli: Path, env_set: dict[str, str]) -> dict:
    """``amd-smi version`` with imports (PYTHONVERBOSE) and library loads (LD_DEBUG) traced."""
    env = {k: v for k, v in os.environ.items() if k not in _ROCM_VARS_SCRUB}
    env.update(env_set)
    with tempfile.TemporaryDirectory(prefix="amdsmi_rocm_path_") as tmp:
        env.update(
            PYTHONVERBOSE="1", PYTHONDONTWRITEBYTECODE="1", LD_DEBUG="files", LD_DEBUG_OUTPUT=os.path.join(tmp, "ld")
        )
        try:
            proc = subprocess.run(
                [str(cli), "version"], env=env, capture_output=True, text=True, timeout=120, cwd=tmp, check=False
            )
            rc, out, err = proc.returncode, proc.stdout or "", proc.stderr or ""
        except (OSError, subprocess.SubprocessError) as exc:
            rc, out, err = 127, "", str(exc)
        ld = "".join(p.read_text(errors="replace") for p in sorted(Path(tmp).glob("ld.*")))
    lib = _CLI_LIBRARY_RE.search(out)
    rocm = _CLI_ROCM_RE.search(out)
    tail = [ln for ln in err.splitlines() if ln.strip() and not ln.startswith(_VERBOSE_NOISE)]
    return {
        "rc": rc,
        "library": lib.group(1) if lib else "",
        "rocm": rocm.group(1) if rocm else "",
        "packages": _amdsmi_packages(err),
        "libs": _tracked_loads(ld),
        "tail": tail[-1] if tail else "",
    }


def _cli_problems(run_: dict, own: dict, roots: list[Path], control: dict | None) -> list[str]:
    why = []
    if control is not None and run_["rc"] != control["rc"]:
        why.append(f"exit {run_['rc']} (control {control['rc']})" + (f": {run_['tail'][:120]}" if run_["tail"] else ""))
    for key in ("library", "rocm"):
        want, source = (own[key], "prefix ships") if own[key] else ((control or {}).get(key, ""), "control reported")
        if not run_[key]:
            why.append(f"reported no {key} version")
        elif want and run_[key] != want:
            why.append(f"reported {key} {run_[key]}, {source} {want}")
    if not run_["packages"]:
        why.append("no amdsmi import observed")
    why += [f"imported {p}" for p in run_["packages"] if not _within(p, roots)]
    if not any(os.path.basename(p).startswith("libamd_smi.so") for p in run_["libs"]):
        why.append("no libamd_smi.so load observed")
    why += [f"loaded {p}" for p in run_["libs"] if not _within(p, roots)]
    return why


def _cli_evidence(run_: dict) -> str:
    return (
        f"rc={run_['rc']} library={run_['library'] or '-'} rocm={run_['rocm'] or '-'} "
        f"amdsmi={','.join(run_['packages']) or '-'} libs={','.join(run_['libs']) or '-'}"
    )


def _rocm_path_isolation(cli: Path, roots: list[Path]) -> list[tuple[str, str, str]]:
    """The CLI must stay on its own install when ROCM_PATH / ROCM_HOME name another tree."""
    own = _own_amdsmi_versions(roots)
    control = _cli_version_run(cli, {})
    why = _cli_problems(control, own, roots, None)
    rows = [
        (
            "FAIL" if why else "PASS",
            "amd-smi version with no ROCm variables stays in the prefix",
            "; ".join(why) or _cli_evidence(control),
        )
    ]
    with tempfile.TemporaryDirectory(prefix="amdsmi_decoy_") as decoy:
        pkg = Path(decoy, "share", "amd_smi", "amdsmi")
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text(_DECOY_INIT)
        for var in _ROCM_VARS:
            run_ = _cli_version_run(cli, {var: decoy})
            why = _cli_problems(run_, own, roots, control)
            rows.append(
                (
                    "FAIL" if why else "PASS",
                    f"amd-smi ignores {var} set to a decoy",
                    f"{var}={decoy}: " + ("; ".join(why) or _cli_evidence(run_)),
                )
            )
    return rows


def _parse_version(text: str) -> tuple[int, ...]:
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", (text or "").strip())
    return tuple(int(g) for g in match.groups()) if match else (0, 0, 0)


def _cli_rows(cli: Path, roots: list[Path]) -> list[tuple[str, str, str]]:
    rows = []
    if cli.is_symlink() and not _within(cli, roots):
        rows.append(("FAIL", "amd-smi links outside the prefix", f"{cli} -> {os.readlink(cli)}"))
    try:
        shebang = cli.read_text(errors="replace").splitlines()[0]
    except (OSError, IndexError):
        shebang = ""
    if shebang.startswith("#!/usr/bin/env python"):
        rows.append(("PASS", "CLI resolves its interpreter from PATH", shebang))
    elif shebang.startswith("#!"):
        rows.append(("FAIL", "CLI is pinned to a fixed interpreter", shebang))
    else:
        rows.append(("SKIP", "amd-smi is not a script", str(cli)))
    return rows


def _module_copies_row(mods: list[Path]) -> tuple[str, str, str]:
    if len(mods) == 1:
        return ("SKIP", "single module copy, drift not applicable", str(mods[0]))
    digests = {str(m): _py_digest(m) for m in mods}
    if len(set(digests.values())) == 1:
        return (
            "PASS",
            f"the {len(mods)} installed module copies are identical",
            f"sha256[:16]={next(iter(digests.values()))}",
        )
    return ("FAIL", "installed module copies have drifted", "; ".join(f"{k}={v}" for k, v in digests.items()))


def _binding_rows(mods: list[Path], roots: list[Path]) -> list[tuple[str, str, str]]:
    """The module binds the prefix's own library; the override variable behaves."""
    # LD_LIBRARY_PATH cleared so the prefix-relative library lookup is what gets exercised.
    env = dict(os.environ)
    env.pop("LD_LIBRARY_PATH", None)
    env["PYTHONPATH"] = str(mods[0].parent)
    probe = [sys.executable, "-c", _AMDSMI_PROBE]
    rows = []
    rc, out, err = _run_plain(probe, env=env)
    loaded = ""
    if rc != 0:
        rows.append(("FAIL", "import amdsmi failed", (err.splitlines()[-1] if err else f"rc={rc}")[:160]))
    else:
        kind, _, loaded = (x.strip() for x in out.partition("|"))
        if kind == "_MissingLibrary":
            rows.append(("FAIL", "import succeeded but no library was bound", out[:160]))
        elif _within(loaded, roots):
            rows.append(("PASS", "binds its own library with no LD_LIBRARY_PATH", loaded))
        else:
            rows.append(("FAIL", "bound a library from outside the prefix", loaded))

    # A valid override must win; an unloadable one must leave import working but unbound.
    libs = sorted({p for root in roots for p in root.glob(f"**/{_AMDSMI_SONAME}")})
    alt = next((p for p in libs if loaded and str(p) != loaded), None)
    if alt is None:
        rows.append(("SKIP", f"no second in-tree {_AMDSMI_SONAME} to override with", ""))
    else:
        rc2, out2, _ = _run_plain(probe, env={**env, "AMDSMI_LIB_OVERRIDE": str(alt)})
        verdict = "PASS" if rc2 == 0 and str(alt) in out2 else "FAIL"
        rows.append((verdict, "AMDSMI_LIB_OVERRIDE takes precedence", f"asked {alt} -> got {out2[:90]}"))
    rc3, out3, _ = _run_plain(probe, env={**env, "AMDSMI_LIB_OVERRIDE": f"/nonexistent/{_AMDSMI_SONAME}"})
    verdict = "PASS" if rc3 == 0 and "_MissingLibrary" in out3 else "FAIL"
    rows.append((verdict, "an unloadable library leaves import working but unbound", out3[:110] or f"rc={rc3}"))

    rc4, out4, err4 = _run_plain(
        [sys.executable, "-c", "import amdsmi; print(amdsmi.amdsmi_get_rocm_version())"], env=env
    )
    rows.append(
        (
            "PASS" if rc4 == 0 else "FAIL",
            "amdsmi_get_rocm_version() through the installed module",
            (out4 or (err4.splitlines()[-1] if err4 else ""))[:110],
        )
    )
    return rows


def check_amdsmi_packaging(roots: list[Path], rocm_version: str) -> dict:
    """Where the amdsmi module lives and which library it binds; ``{checks, counts}``."""
    rows: list[tuple[str, str, str]] = []
    if _parse_version(rocm_version) < _AMDSMI_MIN_VERSION:
        floor = ".".join(map(str, _AMDSMI_MIN_VERSION))
        rows.append(
            ("SKIP", "build predates this module layout", f"rocm_version={rocm_version or 'unknown'} < {floor}")
        )
    elif not (mods := _amdsmi_module_dirs(roots)):
        rows.append(("FAIL", "amdsmi python module is not staged in the prefix", f"looked under {roots[0]}"))
    else:
        cli = _amdsmi_cli(roots)
        rows += _cli_rows(cli, roots) if cli else [("SKIP", "amd-smi CLI not shipped in this prefix", "")]
        rows.append(_module_copies_row(mods))
        rows += _binding_rows(mods, roots)
        if cli is not None:
            rows += _rocm_path_isolation(cli, roots)
    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}
    for verdict, _name, _evidence in rows:
        counts[verdict] += 1
    return {"checks": [{"verdict": v, "name": n, "evidence": e} for v, n, e in rows], "counts": counts}


def main(argv: list[str]) -> int:
    try:
        if argv[:1] == ["install-tar"] and len(argv) == 4:
            _emit(cmd_install_tar(argv[1], argv[2], argv[3]))
        elif argv[:1] == ["install-pip"] and len(argv) == 4:
            _emit(cmd_install_pip(argv[1], argv[2], argv[3]))
        elif argv[:1] == ["sanity"] and len(argv) == 5 and argv[1] in ("tar", "whl"):
            _emit(cmd_sanity(argv[1], argv[2], argv[3], argv[4]))
        else:
            print(__doc__, file=sys.stderr)
            return 2
    finally:
        _cleanup_scratch()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

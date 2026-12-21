# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A pinned Perfetto ``trace_processor_shell`` on the node, for the cases that read Perfetto traces.

provision(): ROCM_TEST_PROFILER_TRACE_PROCESSOR when it names an executable (source "env"); else the pinned release in
the node user's cache (source "cache", checked by SHA-256); else, when downloads are allowed, the pinned Perfetto
release archive from GitHub, checked by the archive's and the binary's SHA-256 before it is used (source "download").
Never raises: without a trace processor the result names the reason, and the cases that need one report their
Perfetto checks as not run (INCONCLUSIVE, never PASS). Standard library only (runs on the node's system Python).
"""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import urllib.request
import zipfile

TP_ENV = "ROCM_TEST_PROFILER_TRACE_PROCESSOR"
VERSION = "v57.2"
URL = f"https://github.com/google/perfetto/releases/download/{VERSION}/linux-amd64.zip"
ZIP_SHA256 = "a5354a4a133cc629bb398da53c95515e5a49d4bd96edfebe1ebc3221c85d936f"
MEMBER = "linux-amd64/trace_processor_shell"
BIN_SHA256 = "55ba613fc6d4f71df81eee2dbfc293020063655c241b3e314bff75345b802684"
DOWNLOAD_TIMEOUT_S = 180


def cache_path() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return Path(base) / "rocm-tests" / "perfetto" / VERSION / "trace_processor_shell"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_ok(p: Path) -> bool:
    try:
        return os.access(p, os.X_OK) and _sha256(p.read_bytes()) == BIN_SHA256
    except OSError:
        return False


def _fetch(url: str, timeout: float) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:  # nosec B310 - fixed https URL, checked by SHA-256
        return r.read()


def provision(download: bool = True, fetch=_fetch, dest: Path | None = None) -> dict:
    """{path, source, version, reason}: path '' with the reason when no trace processor is available."""
    res = {"path": "", "source": "", "version": VERSION, "reason": ""}
    env = os.environ.get(TP_ENV, "")
    if env:
        if os.access(env, os.X_OK):
            return dict(res, path=env, source="env", version="as set")
        return dict(res, reason=f"{TP_ENV}={env} is not an executable file")
    dest = dest or cache_path()
    if _file_ok(dest):
        return dict(res, path=str(dest), source="cache")
    if not download:
        return dict(res, reason="not provisioned (download not allowed: ROCM_TEST_PKG_ON_MISSING)")
    try:
        data = fetch(URL, DOWNLOAD_TIMEOUT_S)
    except Exception as e:  # any network failure is a recorded reason
        return dict(res, reason=f"download failed: {type(e).__name__}: {str(e)[:160]}")
    if _sha256(data) != ZIP_SHA256:
        return dict(res, reason=f"download checksum mismatch ({_sha256(data)[:12]} instead of {ZIP_SHA256[:12]})")
    try:
        binary = zipfile.ZipFile(io.BytesIO(data)).read(MEMBER)
    except (KeyError, zipfile.BadZipFile) as e:
        return dict(res, reason=f"archive unreadable: {e}")
    if _sha256(binary) != BIN_SHA256:
        return dict(res, reason="trace_processor_shell checksum mismatch in the archive")
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{dest.name}.{os.getpid()}.tmp")
        tmp.write_bytes(binary)
        tmp.chmod(0o700)
        os.replace(tmp, dest)
    except OSError as e:
        return dict(res, reason=f"cannot write {dest}: {e}")
    return dict(res, path=str(dest), source="download")

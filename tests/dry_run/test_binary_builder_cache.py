# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Validate BinaryBuilder rebuild decisions using a fake hipcc (no GPU or ROCm needed)."""

from __future__ import annotations

import os
from pathlib import Path
import stat

import pytest

from framework.builder.binary_builder import BinaryBuilder

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.quick,  # type: ignore[attr-defined]
    pytest.mark.layer.runtime,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

# Records every invocation in ``calls`` next to the script, fails while a ``fail``
# file exists, otherwise writes a dummy binary to the path given after ``-o``.
_FAKE_HIPCC = """#!/bin/sh
here="$(dirname "$0")"
echo run >> "$here/calls"
if [ -e "$here/fail" ]; then
    echo "fake hipcc failure" >&2
    exit 1
fi
while [ $# -gt 0 ]; do
    if [ "$1" = "-o" ]; then
        out="$2"
    fi
    shift
done
echo binary > "$out"
"""


def _make_rocm(root: Path) -> Path:
    """Create a fake ROCm install at *root* whose bin/hipcc is the recording script."""
    hipcc = root / "bin" / "hipcc"
    hipcc.parent.mkdir(parents=True)
    hipcc.write_text(_FAKE_HIPCC, encoding="utf-8")
    hipcc.chmod(hipcc.stat().st_mode | stat.S_IXUSR)
    return root


def _calls(rocm: Path) -> int:
    log = rocm / "bin" / "calls"
    return len(log.read_text(encoding="utf-8").splitlines()) if log.exists() else 0


@pytest.fixture
def src(tmp_path: Path) -> str:
    """A source file with an old mtime so any freshly built binary is newer."""
    path = tmp_path / "kernel.cpp"
    path.write_text("int main() { return 0; }\n", encoding="utf-8")
    os.utime(path, (1_000_000_000, 1_000_000_000))
    return str(path)


@pytest.fixture
def rocm(tmp_path: Path) -> Path:
    return _make_rocm(tmp_path / "rocm_a")


@pytest.fixture
def output(tmp_path: Path) -> str:
    return str(tmp_path / "build" / "kernel")


def test_same_inputs_skip_rebuild(src: str, rocm: Path, output: str) -> None:
    """An unchanged command with a current binary must not invoke hipcc again."""
    builder = BinaryBuilder()
    builder.compile(src=src, output=output, rocm_dir=str(rocm), arch="gfx942")
    builder.compile(src=src, output=output, rocm_dir=str(rocm), arch="gfx942")
    assert _calls(rocm) == 1


def test_arch_change_rebuilds(src: str, rocm: Path, output: str) -> None:
    """Switching --offload-arch must rebuild instead of reusing the other GPU's binary."""
    builder = BinaryBuilder()
    builder.compile(src=src, output=output, rocm_dir=str(rocm), arch="gfx942")
    builder.compile(src=src, output=output, rocm_dir=str(rocm), arch="gfx950")
    assert _calls(rocm) == 2


def test_flag_change_rebuilds(src: str, rocm: Path, output: str) -> None:
    """Changing optimisation, extra flags, or include dirs must rebuild."""
    builder = BinaryBuilder()
    builder.compile(src=src, output=output, rocm_dir=str(rocm))
    builder.compile(src=src, output=output, rocm_dir=str(rocm), opt="-O0")
    builder.compile(src=src, output=output, rocm_dir=str(rocm), opt="-O0", extra_flags=["-DFOO=1"])
    builder.compile(
        src=src, output=output, rocm_dir=str(rocm), opt="-O0", extra_flags=["-DFOO=1"], include_dirs=["/inc"]
    )
    assert _calls(rocm) == 4


def test_rocm_install_change_rebuilds(tmp_path: Path, src: str, rocm: Path, output: str) -> None:
    """Pointing at a different ROCm install must rebuild with that install's hipcc."""
    rocm_b = _make_rocm(tmp_path / "rocm_b")
    builder = BinaryBuilder()
    builder.compile(src=src, output=output, rocm_dir=str(rocm))
    builder.compile(src=src, output=output, rocm_dir=str(rocm_b))
    assert (_calls(rocm), _calls(rocm_b)) == (1, 1)


def test_newer_source_rebuilds(src: str, rocm: Path, output: str) -> None:
    """The original rule still applies: a source newer than the binary forces a rebuild."""
    builder = BinaryBuilder()
    builder.compile(src=src, output=output, rocm_dir=str(rocm))
    future = os.path.getmtime(output) + 100
    os.utime(src, (future, future))
    builder.compile(src=src, output=output, rocm_dir=str(rocm))
    assert _calls(rocm) == 2


def test_binary_without_fingerprint_rebuilds(src: str, rocm: Path, output: str) -> None:
    """A binary left by an older version (no fingerprint file) is rebuilt once, then cached."""
    builder = BinaryBuilder()
    builder.compile(src=src, output=output, rocm_dir=str(rocm))
    os.remove(output + ".fingerprint")
    builder.compile(src=src, output=output, rocm_dir=str(rocm))
    builder.compile(src=src, output=output, rocm_dir=str(rocm))
    assert _calls(rocm) == 2


def test_failed_build_is_not_cached(src: str, rocm: Path, output: str) -> None:
    """A failed rebuild must not leave the stale binary looking current for the new command."""
    builder = BinaryBuilder()
    builder.compile(src=src, output=output, rocm_dir=str(rocm), arch="gfx942")

    (rocm / "bin" / "fail").touch()
    with pytest.raises(AssertionError):
        builder.compile(src=src, output=output, rocm_dir=str(rocm), arch="gfx950")
    assert not os.path.exists(output + ".fingerprint")

    (rocm / "bin" / "fail").unlink()
    builder.compile(src=src, output=output, rocm_dir=str(rocm), arch="gfx950")
    assert _calls(rocm) == 3

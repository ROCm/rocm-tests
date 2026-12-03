# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Validate --bucket CI tier selection (quick < standard < comprehensive < full) in markers_plugin."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

from framework.markers.taxonomy import CI_BUCKETS, ci_bucket_markers

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.quick,  # type: ignore[attr-defined]
    pytest.mark.layer.runtime,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TIERS = ("quick", "standard", "comprehensive", "full")

_TEST_SOURCE = "import pytest\n\n" + "".join(
    f'@getattr(pytest.mark, "ci.{prefix}{tier}")\n'
    f'@getattr(pytest.mark, "hw.{"gpu" if tier == "quick" else "cpu_only"}")\n'
    f"def test_{prefix.replace('.', '_')}{tier}():\n    pass\n\n"
    for prefix in ("", "rl.", "rs.")
    for tier in _TIERS
)


def _collect(tmp_path: Path, *args: str) -> set[str]:
    """Collect the sample module in a subprocess with only markers_plugin loaded."""
    (tmp_path / "test_sample.py").write_text(_TEST_SOURCE)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(_REPO_ROOT / "pyproject.toml"),
            f"--rootdir={tmp_path}",
            "--noconftest",
            "-p",
            "framework.plugins.markers_plugin",
            "--collect-only",
            "-q",
            "test_sample.py",
            *args,
        ],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(_REPO_ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    return {line.split("::", 1)[1] for line in result.stdout.splitlines() if "::" in line}


@pytest.mark.parametrize(
    ("bucket", "expected"),
    [
        ("quick", {"ci.quick"}),
        ("standard", {"ci.quick", "ci.standard"}),
        ("comprehensive", {"ci.quick", "ci.standard", "ci.comprehensive"}),
        ("full", {"ci.quick", "ci.standard", "ci.comprehensive", "ci.full"}),
        ("rl.standard", {"ci.rl.quick", "ci.rl.standard"}),
        ("rs.full", {"ci.rs.quick", "ci.rs.standard", "ci.rs.comprehensive", "ci.rs.full"}),
    ],
)
def test_ci_bucket_markers(bucket, expected):
    assert ci_bucket_markers(bucket) == expected


def test_ci_buckets_cover_plain_and_component_tiers():
    assert set(CI_BUCKETS) == {f"{p}{t}" for p in ("", "rl.", "rs.") for t in _TIERS}


@pytest.mark.parametrize("prefix", ["", "rl.", "rs."])
@pytest.mark.parametrize("tier", _TIERS)
def test_bucket_selects_tier_and_smaller_within_namespace(tmp_path, prefix, tier):
    """--bucket=<prefix><tier> selects that tier and smaller ones, never another namespace."""
    smaller = _TIERS[: _TIERS.index(tier) + 1]
    expected = {f"test_{prefix.replace('.', '_')}{t}" for t in smaller}
    assert _collect(tmp_path, f"--bucket={prefix}{tier}") == expected


def test_bucket_is_anded_with_m(tmp_path):
    assert _collect(tmp_path, "--bucket=comprehensive", "-m", "hw.cpu_only") == {"test_standard", "test_comprehensive"}


def test_m_matches_ci_literally_without_bucket(tmp_path):
    assert _collect(tmp_path, "-m", "ci.comprehensive") == {"test_comprehensive"}


def test_no_bucket_selects_everything(tmp_path):
    assert len(_collect(tmp_path)) == 3 * len(_TIERS)


def test_invalid_bucket_is_rejected(tmp_path):
    assert _collect(tmp_path, "--bucket=nightly") == set()

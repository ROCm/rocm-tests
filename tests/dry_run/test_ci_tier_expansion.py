# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Validate -m CI tier expansion (quick ⊂ standard ⊂ comprehensive ⊂ full) in markers_plugin."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

from framework.plugins.markers_plugin import expand_ci_tiers

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.quick,  # type: ignore[attr-defined]
    pytest.mark.layer.runtime,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]

_REPO_ROOT = Path(__file__).resolve().parents[2]

_TEST_SOURCE = """
import pytest

@getattr(pytest.mark, "ci.quick")
def test_quick():
    pass

@getattr(pytest.mark, "ci.standard")
def test_standard():
    pass

@getattr(pytest.mark, "ci.comprehensive")
def test_comprehensive():
    pass

@getattr(pytest.mark, "ci.full")
def test_full():
    pass

"""
_TEST_SOURCE += "".join(
    f'@getattr(pytest.mark, "ci.{c}.{t}")\ndef test_{c}_{t}():\n    pass\n\n'
    for c in ("rl", "rs")
    for t in ("quick", "standard", "comprehensive", "full")
)


@pytest.mark.parametrize(
    ("markexpr", "expected"),
    [
        ("ci.quick", "ci.quick"),
        ("ci.standard", "(ci.standard or ci.quick)"),
        ("ci.comprehensive", "(ci.comprehensive or ci.standard or ci.quick)"),
        ("ci.full", "(ci.full or ci.comprehensive or ci.standard or ci.quick)"),
        ("ci.standard and hw.gpu", "(ci.standard or ci.quick) and hw.gpu"),
        ("not ci.standard", "not (ci.standard or ci.quick)"),
        ("ci.rl.standard", "(ci.rl.standard or ci.rl.quick)"),
        ("ci.rs.comprehensive", "(ci.rs.comprehensive or ci.rs.standard or ci.rs.quick)"),
        ("ci.smoke_e2e", "ci.smoke_e2e"),
        ("ci.standardx or xci.standard", "ci.standardx or xci.standard"),
        ("hw.gpu", "hw.gpu"),
    ],
)
def test_expand_ci_tiers(markexpr, expected):
    assert expand_ci_tiers(markexpr) == expected


@pytest.mark.parametrize("markexpr", ["ci.standard and hw.gpu", "ci.full", "not ci.comprehensive", "ci.rs.full"])
def test_expand_ci_tiers_is_idempotent(markexpr):
    once = expand_ci_tiers(markexpr)
    assert expand_ci_tiers(once) == once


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
    ("markexpr", "expected"),
    [
        ("ci.quick", {"test_quick"}),
        ("ci.standard", {"test_quick", "test_standard"}),
        ("ci.comprehensive", {"test_quick", "test_standard", "test_comprehensive"}),
        ("ci.full", {"test_quick", "test_standard", "test_comprehensive", "test_full"}),
    ],
)
def test_m_selects_lower_tiers(tmp_path, markexpr, expected):
    assert _collect(tmp_path, "-m", markexpr) == expected


@pytest.mark.parametrize("component", ["rl", "rs"])
@pytest.mark.parametrize(
    ("tier", "expected_tiers"),
    [
        ("quick", ["quick"]),
        ("standard", ["quick", "standard"]),
        ("comprehensive", ["quick", "standard", "comprehensive"]),
        ("full", ["quick", "standard", "comprehensive", "full"]),
    ],
)
def test_m_selects_lower_component_tiers(tmp_path, component, tier, expected_tiers):
    """ci.<component>.<tier> nests within its own component and never pulls in plain or other-component tiers."""
    expected = {f"test_{component}_{t}" for t in expected_tiers}
    assert _collect(tmp_path, "-m", f"ci.{component}.{tier}") == expected


def test_ci_tier_exact_disables_expansion(tmp_path):
    assert _collect(tmp_path, "-m", "ci.comprehensive", "--ci-tier-exact") == {"test_comprehensive"}
    assert _collect(tmp_path, "-m", "ci.rs.full", "--ci-tier-exact") == {"test_rs_full"}

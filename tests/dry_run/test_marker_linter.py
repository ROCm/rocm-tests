# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Validate MarkerLinter schema checks and the runtime.* ↔ ci.* pairing warning."""

from __future__ import annotations

from pathlib import Path

import pytest

from framework.markers.linter import MarkerLinter

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.quick,  # type: ignore[attr-defined]
    pytest.mark.layer.runtime,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]


def _lint(path: Path, *markers: str) -> list:
    """Write a one-test module carrying ``markers`` and lint it."""
    decorators = "".join(f"@pytest.mark.{m}\n" for m in markers)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"import pytest\n\n{decorators}def test_sample():\n    pass\n")
    return MarkerLinter().lint_file(str(path))


@pytest.mark.parametrize(
    ("runtime", "ci"),
    [("fast", "quick"), ("medium", "standard"), ("soak", "full")],
)
def test_matching_pair_is_clean(tmp_path, runtime, ci):
    violations = _lint(tmp_path / "test_x.py", "hw.gpu", "layer.runtime", f"ci.{ci}", f"runtime.{runtime}")
    assert violations == []


def test_mismatched_pair_is_warning(tmp_path):
    violations = _lint(tmp_path / "test_x.py", "hw.gpu", "layer.runtime", "ci.quick", "runtime.soak")
    assert len(violations) == 1
    assert violations[0].severity == "warning"
    assert "runtime.soak usually pairs with ci.full" in violations[0].message


@pytest.mark.parametrize("runtime", ["fast", "medium", "soak"])
def test_comprehensive_is_exempt_from_pairing(tmp_path, runtime):
    violations = _lint(tmp_path / "test_x.py", "hw.gpu", "layer.runtime", "ci.comprehensive", f"runtime.{runtime}")
    assert violations == []


@pytest.mark.parametrize("old", ["pr", "nightly", "weekly"])
def test_legacy_ci_values_are_rejected(tmp_path, old):
    violations = _lint(tmp_path / "test_x.py", "hw.gpu", "layer.runtime", f"ci.{old}", "runtime.fast")
    assert [v.severity for v in violations] == ["error"]
    assert f"Invalid marker 'ci.{old}'" in violations[0].message


def test_missing_ci_is_error(tmp_path):
    violations = _lint(tmp_path / "test_x.py", "hw.gpu", "layer.runtime", "runtime.fast")
    assert [v.severity for v in violations] == ["error"]
    assert "Missing required marker dimension 'ci.*'" in violations[0].message


def test_function_ci_overrides_profile_ci(tmp_path, monkeypatch):
    """A function-level ci.* replaces the profile's ci.* (mirrors markers_plugin), so no pairing warning."""
    monkeypatch.chdir(tmp_path)
    violations = _lint(Path("tests/e2e/kfd/test_x.py"), "ci.comprehensive", "runtime.soak")
    assert violations == []


def test_format_violations_includes_severity(tmp_path):
    violations = _lint(tmp_path / "test_x.py", "hw.gpu", "layer.runtime", "ci.quick", "runtime.soak")
    assert "[warning]" in MarkerLinter.format_violations(violations)


@pytest.mark.parametrize("component", ["rl", "rs"])
@pytest.mark.parametrize(
    ("runtime", "tier"),
    [("fast", "quick"), ("medium", "standard"), ("soak", "full"), ("soak", "comprehensive")],
)
def test_component_tier_satisfies_ci_and_pairs(tmp_path, component, runtime, tier):
    violations = _lint(
        tmp_path / "test_x.py", "hw.gpu", "layer.runtime", f"ci.{component}.{tier}", f"runtime.{runtime}"
    )
    assert violations == []


def test_component_tier_mismatch_is_warning(tmp_path):
    violations = _lint(tmp_path / "test_x.py", "hw.gpu", "layer.runtime", "ci.rl.quick", "runtime.soak")
    assert [v.severity for v in violations] == ["warning"]
    assert "found ci.rl.quick" in violations[0].message


@pytest.mark.parametrize("bad", ["ci.rx.quick", "ci.rl.nightly", "ci.rl"])
def test_unknown_component_or_tier_is_error(tmp_path, bad):
    violations = _lint(tmp_path / "test_x.py", "hw.gpu", "layer.runtime", bad, "runtime.fast")
    assert [v.severity for v in violations] == ["error"]
    assert "Invalid marker" in violations[0].message


def test_component_tier_overrides_profile_ci(tmp_path, monkeypatch):
    """ci.rs.full replaces the kfd profile's ci.standard, so runtime.soak pairs cleanly."""
    monkeypatch.chdir(tmp_path)
    violations = _lint(Path("tests/e2e/kfd/test_x.py"), "ci.rs.full", "runtime.soak")
    assert violations == []

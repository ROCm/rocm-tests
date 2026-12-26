# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.hw.cpu_only,  # type: ignore[attr-defined]
    pytest.mark.ci.pr,  # type: ignore[attr-defined]
    pytest.mark.layer.runtime,  # type: ignore[attr-defined]
    pytest.mark.runtime.fast,  # type: ignore[attr-defined]
]


def _load_module():
    module_path = Path(__file__).resolve().parents[2] / ".github" / "scripts" / "resolve_manual_runner.py"
    spec = importlib.util.spec_from_file_location("resolve_manual_runner", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _blank_overrides() -> dict[str, str]:
    return {
        "name": "",
        "artifact_group": "",
        "gpu_arch": "",
        "compiler_gpu_arch": "",
        "tests_filters": "",
        "extra_docker_args": "",
    }


@pytest.fixture(scope="module")
def resolver():
    return _load_module()


@pytest.fixture
def stub_testplan(tmp_path: Path) -> Path:
    testplan = tmp_path / "testplan.ini"
    testplan.write_text(
        "\n".join(
            [
                "[linux-gfx942-gpu-rocm-devops-qa]",
                "runs_on = linux-gfx942-gpu-rocm-devops-qa",
                "target_available = true",
                "artifact_group = gfx942_dgpu",
                "gpu_arch = gfx942",
                "compiler_gpu_arch = gfx942",
                "tests_filters = hw.gpu and ci.nightly",
                "extra_docker_args = --ipc host",
                "",
                "[linux-gfx1100-gpu-rocm-devops-qa]",
                "runs_on = linux-gfx1100-gpu-rocm-devops-qa",
                "target_available = true",
                "artifact_group = gfx1100_dgpu",
                "gpu_arch = gfx1100",
                "compiler_gpu_arch = gfx1100",
                "tests_filters = hw.gpu and ci.pr",
                "extra_docker_args = --group-add video",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return testplan


def test_nominal_resolve_returns_expected_values(resolver, stub_testplan: Path):
    values = resolver.resolve(
        stub_testplan,
        "Navi31 | linux-gfx1100-gpu-rocm-devops-qa | Enabled",
        overrides=_blank_overrides(),
    )

    assert values == {
        "name": "linux-gfx1100-gpu-rocm-devops-qa",
        "runs_on": "linux-gfx1100-gpu-rocm-devops-qa",
        "artifact_group": "gfx1100_dgpu",
        "gpu_arch": "gfx1100",
        "compiler_gpu_arch": "gfx1100",
        "tests_filters": "hw.gpu and ci.pr",
        "extra_docker_args": "--group-add video",
    }


def test_arch_family_override_clears_stale_compiler_arch(resolver, stub_testplan: Path):
    values = resolver.resolve(
        stub_testplan,
        "linux-gfx1100-gpu-rocm-devops-qa",
        overrides={**_blank_overrides(), "gpu_arch": "gfx1151"},
    )

    assert values["gpu_arch"] == "gfx1151"
    assert values["compiler_gpu_arch"] == "gfx1151"
    assert values["compiler_gpu_arch"] != "gfx1100"


def test_user_override_takes_precedence(resolver, stub_testplan: Path):
    values = resolver.resolve(
        stub_testplan,
        "linux-gfx942-gpu-rocm-devops-qa",
        overrides={
            "name": "linux-custom-platform",
            "artifact_group": "custom_artifacts",
            "gpu_arch": "gfx942",
            "compiler_gpu_arch": "gfx942",
            "tests_filters": "hw.gpu and ci.weekly",
            "extra_docker_args": "--ulimit memlock=-1:-1",
        },
    )

    assert values["name"] == "linux-custom-platform"
    assert values["artifact_group"] == "custom_artifacts"
    assert values["tests_filters"] == "hw.gpu and ci.weekly"
    assert values["extra_docker_args"] == "--ulimit memlock=-1:-1"


def test_explicit_compiler_override_takes_precedence_over_arch_reset(resolver, stub_testplan: Path):
    values = resolver.resolve(
        stub_testplan,
        "linux-gfx1100-gpu-rocm-devops-qa",
        overrides={
            **_blank_overrides(),
            "gpu_arch": "gfx1151",
            "compiler_gpu_arch": "gfx1201",
        },
    )

    assert values["gpu_arch"] == "gfx1151"
    assert values["compiler_gpu_arch"] == "gfx1201"


def test_missing_required_field_raises_value_error(resolver, tmp_path: Path):
    testplan = tmp_path / "testplan.ini"
    testplan.write_text(
        "\n".join(
            [
                "[linux-gfx942-gpu-rocm-devops-qa]",
                "runs_on = linux-gfx942-gpu-rocm-devops-qa",
                "target_available = true",
                "artifact_group =",
                "gpu_arch = gfx942",
                "tests_filters = hw.gpu and ci.nightly",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"missing artifact_group"):
        resolver.resolve(
            testplan,
            "linux-gfx942-gpu-rocm-devops-qa",
            overrides=_blank_overrides(),
        )


def test_unknown_runner_label_raises_value_error(resolver, stub_testplan: Path):
    with pytest.raises(ValueError, match=r"Expected one testplan\.ini entry for runner"):
        resolver.resolve(
            stub_testplan,
            "MI355 | linux-does-not-exist | Enabled",
            overrides=_blank_overrides(),
        )


def test_disabled_runner_raises_value_error(resolver, tmp_path: Path):
    testplan = tmp_path / "testplan.ini"
    testplan.write_text(
        "\n".join(
            [
                "[linux-gfx942-gpu-rocm-devops-qa]",
                "runs_on = linux-gfx942-gpu-rocm-devops-qa",
                "target_available = false",
                "artifact_group = gfx942_dgpu",
                "gpu_arch = gfx942",
                "compiler_gpu_arch = gfx942",
                "tests_filters = hw.gpu and ci.nightly",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"is disabled in testplan\.ini"):
        resolver.resolve(
            testplan,
            "linux-gfx942-gpu-rocm-devops-qa",
            overrides=_blank_overrides(),
        )


def test_non_linux_runner_raises_value_error(resolver, tmp_path: Path):
    testplan = tmp_path / "testplan.ini"
    testplan.write_text(
        "\n".join(
            [
                "[windows-gfx1100-gpu-rocm-devops-qa]",
                "runs_on = windows-gfx1100-gpu-rocm-devops-qa",
                "target_available = true",
                "artifact_group = gfx1100_dgpu",
                "gpu_arch = gfx1100",
                "compiler_gpu_arch = gfx1100",
                "tests_filters = hw.gpu and ci.pr",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r"requires a Linux runner"):
        resolver.resolve(
            testplan,
            "windows-gfx1100-gpu-rocm-devops-qa",
            overrides=_blank_overrides(),
        )

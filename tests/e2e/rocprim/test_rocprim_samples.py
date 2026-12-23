# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_rocprim_samples.py -- rocPRIM sample workflow system tests.

Linux: runs the sample-style workflows from the legacy sample suite inside the shared
rocPRIM CMake/GTest binary used by tests/e2e/rocprim/ (one ``--gtest_filter`` per case).

Windows: the HIP SDK has no CMake HIP language support, so the same four workflows are
built as standalone ``sample_*.exe`` files with hipcc. Each prints ``QA PASS: ...`` and
exits 0, or prints ``QA FAIL: ...`` and exits non-zero.
"""

import pathlib

import pytest

# (GTest filter on Linux, standalone executable name on Windows)
_SAMPLES = [
    pytest.param(
        "RocprimSampleTests.RunningStatistics",
        "sample_running_statistics",
        id="running-statistics",
    ),
    pytest.param(
        "RocprimSampleTests.TopKFrequency",
        "sample_topk_frequency",
        id="topk-frequency",
    ),
    pytest.param(
        "RocprimSampleTests.MlFeatureEngineering",
        "sample_ml_feature_engineering",
        id="ml-feature-engineering",
    ),
    pytest.param(
        "RocprimSampleTests.EtlWorkflow",
        "sample_etl_workflow",
        id="etl-workflow",
    ),
]


def _run_gtest_case(target_executor, ld_path: dict, binary: str, gtest_filter: str) -> None:
    """Linux: run one GTest case from the shared ``rocprim_tests`` binary."""
    ld = ld_path["LD_LIBRARY_PATH"]
    result = target_executor.run(
        f"env LD_LIBRARY_PATH={ld} " f"{binary} --gtest_filter={gtest_filter}",
        timeout=600.0,
    )
    assert result.ok, (
        f"rocprim sample {gtest_filter} failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert "FAILED" not in result.stdout, f"rocprim sample {gtest_filter} reported failures:\n{result.stdout[:2000]}"
    assert (
        "PASSED" in result.stdout or "All tests passed!" in result.stdout
    ), f"rocprim sample {gtest_filter} pass token not found in stdout:\n{result.stdout[:2000]}"


def _run_windows_sample(target_executor, build_dir: str, sample: str) -> None:
    """Windows: run one standalone ``sample_*.exe``; it reports through ``QA PASS`` / ``QA FAIL`` and its exit code."""
    # PureWindowsPath: backslashes whatever OS the coordinator runs on. cmd.exe has no ``env``;
    # the SDK runtime DLLs sit next to the exe (see src/CMakeLists.txt).
    exe = pathlib.PureWindowsPath(build_dir, f"{sample}.exe")
    result = target_executor.run(f'"{exe}"', timeout=300.0)
    detail = f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"

    assert result.ok, f"rocprim sample {sample} failed (exit={result.exit_code}):\n{detail}"
    assert "QA FAIL" not in result.stdout + result.stderr, f"rocprim sample {sample} reported QA FAIL:\n{detail}"
    assert "QA PASS" in result.stdout, f"rocprim sample {sample}: QA PASS not found:\n{detail}"


@pytest.mark.os.both
@pytest.mark.runtime.fast
@pytest.mark.parametrize(("gtest_filter", "windows_sample"), _SAMPLES)
def test_rocprim_samples(
    request: pytest.FixtureRequest,
    target_executor,
    ld_path: dict,
    rocprim_target_is_windows: bool,
    gtest_filter: str,
    windows_sample: str,
):
    """Run one rocPRIM sample workflow and validate its CPU-reference checks."""
    # Resolve only the fixture that matches the target OS: each build fixture skips on the other one.
    if rocprim_target_is_windows:
        _run_windows_sample(target_executor, request.getfixturevalue("rocprim_samples_dir"), windows_sample)
    else:
        _run_gtest_case(target_executor, ld_path, request.getfixturevalue("rocprim_tests_binary"), gtest_filter)

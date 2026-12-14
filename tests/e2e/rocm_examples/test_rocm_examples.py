# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Build and run the public ROCm/rocm-examples CTest suite, split by category.

The full CTest suite is bucketed into a few stable categories (by test-name
prefix) and each runs as its own parametrized test, so a failure isolates to an
area (e.g. env-dependent tools) instead of reddening the whole suite.

A sample whose binary was never built shows up in CTest as "Not Run". That is a
build failure and fails the category. A category whose tools are not installed,
or that has no tests configured, fails setup.
"""

import re

import pytest

# hipBLASLt extended API tests that fail with HIPBLAS_STATUS_INVALID_VALUE due to
# known issues and some of them needs extra dependencies like dual gpu / asic
# specific etc. Moving them to excluded list
_KNOWN_FAILING_NAMES = (
    "hipblaslt_gemm_get_algo_by_index_ext",
    "hipblaslt_gemm_get_all_algos_ext",
    "hipblaslt_gemm_tuning_splitk_ext",
    "hipblaslt_gemm_tuning_wgm_ext",
    "hipblaslt_gemm_dgelu_bgradb_ext",
    "hipblaslt_gemm_ext_bgradb",
)
_KNOWN_FAILING = "|".join(f"^{n}$" for n in _KNOWN_FAILING_NAMES)

# (category id, ctest -R name-regex). Buckets map to the rocm-examples areas by
# test-name prefix. "tools" (rocgdb, rocprofv3, rocprof-compute, rocprof-systems
# samples) needs the debugger and profiler tools from the ROCm install.
_CATEGORIES = [
    ("applications", r"^applications([_-]|$)"),
    ("hip_basic", r"^hip([_-]|$)"),
    (
        "libraries",
        r"^(rocblas|rocsparse|rocsolver|rocfft|rocrand|rocprim|rocthrust|rocwmma|rocalution|"
        r"rocjpeg|rocdecode|hipblas|hipblaslt|hipfft|hipsolver|hipsparse|"
        r"hipsparselt|hiprand|hipcub|hipdnn|hiptensor|rccl|composable)([_-]|$)",
    ),
    ("tutorials", r"^(reduction|programming)([_-]|$)"),
    # rocprofiler-sdk API samples need the profiler runtime data (metrics
    # config.yaml + aqlprofile) from the --rocprofiler-sdk artifact.
    ("profiler_sdk", r"^rocprofiler([_-]|$)"),
    ("tools", r"^(rocgdb|rocprofv3|rocprof)-"),
]


def _ctest_summary(out: str) -> str:
    """Trim CTest output to the summary + failed-test lines (avoids dumping the whole log)."""
    keep = [
        line
        for line in out.splitlines()
        if (
            "tests passed" in line
            or "tests failed" in line
            or "***Failed" in line
            or "(Failed)" in line
            or line.strip().startswith(("The following tests FAILED", "Errors while running"))
        )
    ]
    return "\n".join(keep[-40:]) or out[-1500:]


# CTest lists each failure as "<num> - <name> (<status>)". A status of "Not Run"
# means CTest could not find the sample's executable -- i.e. the binary was not
# built -- as opposed to a sample that ran and failed ("Failed", "Timeout",
# "Subprocess aborted", "SEGFAULT", ...).
_FAILED_LINE = re.compile(r"^\s*\d+\s*-\s*(?P<name>\S+)\s*\((?P<status>[^)]+)\)\s*$")
_NOT_AVAILABLE_STATUS = "not run"


def _partition_ctest_failures(out: str) -> tuple[list[str], list[str]]:
    """Split CTest failure lines into (not-available, real-failure) name lists."""
    not_available: list[str] = []
    real_failures: list[str] = []
    for line in out.splitlines():
        m = _FAILED_LINE.match(line)
        if not m:
            continue
        entry = f"{m.group('name')} ({m.group('status').strip()})"
        if m.group("status").strip().lower() == _NOT_AVAILABLE_STATUS:
            not_available.append(entry)
        else:
            real_failures.append(entry)
    return not_available, real_failures


@pytest.mark.ci.full
@pytest.mark.runtime.medium
@pytest.mark.parametrize(("category", "pattern"), _CATEGORIES, ids=[c[0] for c in _CATEGORIES])
def test_rocm_examples(
    target_executor, ld_path: dict, rock_dir: str, rocm_examples_category_build_dir: str, category: str, pattern: str
):
    """Run one rocm-examples CTest category and assert it is fully green."""
    ld = ld_path["LD_LIBRARY_PATH"]
    rocm_bin = f"{rock_dir}/bin"
    result = target_executor.run(
        f"env PATH={rocm_bin}:$PATH LD_LIBRARY_PATH={ld} ROCM_PATH={rock_dir} "
        f"ctest --test-dir {rocm_examples_category_build_dir} --output-on-failure "
        f"-R {pattern!r} -E {_KNOWN_FAILING!r}",
        timeout=7200,
    )
    not_run, _ = _partition_ctest_failures(result.stdout)
    fully_green = result.ok and "100% tests passed" in result.stdout
    assert fully_green, (
        f"rocm-examples category {category!r} CTest not fully green (exit={result.exit_code}):\n"
        + (f"configured but not built: {', '.join(not_run)}\n" if not_run else "")
        + _ctest_summary(result.stdout)
    )


@pytest.mark.ci.full
@pytest.mark.runtime.medium
def test_rocm_examples_full(target_executor, ld_path: dict, rock_dir: str, rocm_examples_full_build_dir: str):
    """Run every rocm-examples CTest test, RPP examples included.

    It runs ``ctest --output-on-failure`` over the whole build with the same
    known-failing exclusion as the category runs, so there is no category split and
    no gate for the tools or profiler samples here: a sample that cannot run on this
    install fails, and so does a "Not Run" sample (configured but not built).
    """
    ld = ld_path["LD_LIBRARY_PATH"]
    rocm_bin = f"{rock_dir}/bin"
    result = target_executor.run(
        f"env PATH={rocm_bin}:$PATH LD_LIBRARY_PATH={ld} ROCM_PATH={rock_dir} "
        f"ctest --test-dir {rocm_examples_full_build_dir} --output-on-failure -E {_KNOWN_FAILING!r}",
        timeout=7200,
    )
    not_run, real_failures = _partition_ctest_failures(result.stdout)
    fully_green = result.ok and "100% tests passed" in result.stdout
    assert fully_green, (
        f"rocm-examples full CTest run not fully green (exit={result.exit_code}):\n"
        + (f"failed: {', '.join(real_failures)}\n" if real_failures else "")
        + (f"configured but not built: {', '.join(not_run)}\n" if not_run else "")
        + _ctest_summary(result.stdout)
    )

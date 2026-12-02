# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Build and run the public ROCm/rocm-examples CTest suite, split by category.

The full CTest suite is bucketed into a few stable categories (by test-name
prefix) and each runs as its own parametrized test, so a failure isolates to an
area (e.g. env-dependent tools) instead of reddening the whole suite.

A sample whose binary was never built shows up in CTest as "Not Run". That is a
build failure and fails the category, unless the sample is listed in
``_OPTIONAL_COMPONENT_SAMPLES`` and its component is not installed (e.g.
Applications/monte_carlo_pi needs hipCUB, absent from the nightly split-artifact
install). Those samples are named in a warning and the category passes on the rest.
"""

import re
import shlex
import warnings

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
# test-name prefix. "tools" (rocgdb/rocprof/rocprofv3) needs debugger/profiler
# environments and typically fails on a plain runner.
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
    # config.yaml + aqlprofile) from the --rocprofiler-sdk artifact; gated below.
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
# built because a required ROCm component is absent -- as opposed to a sample that
# ran and failed ("Failed", "Timeout", "Subprocess aborted", "SEGFAULT", ...).
_FAILED_LINE = re.compile(r"^\s*\d+\s*-\s*(?P<name>\S+)\s*\((?P<status>[^)]+)\)\s*$")
_NOT_AVAILABLE_STATUS = "not run"


#: Samples that need a ROCm component some installs do not ship:
#: CTest name -> (component, path under rock_dir that exists when it is installed).
_OPTIONAL_COMPONENT_SAMPLES = {
    "applications_monte_carlo_pi": ("hipCUB", "include/hipcub/hipcub.hpp"),
}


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


def _split_not_run(target_executor, rock_dir: str, not_run: list[str]) -> tuple[list[str], list[str]]:
    """Split "Not Run" entries into (optional component absent, configured but not built)."""
    component_absent: list[str] = []
    unbuilt: list[str] = []
    for entry in not_run:
        name = entry.split(" ", 1)[0]
        optional = _OPTIONAL_COMPONENT_SAMPLES.get(name)
        if optional:
            component, path = optional
            if not target_executor.run(f"test -e {shlex.quote(f'{rock_dir}/{path}')}", timeout=60).ok:
                component_absent.append(f"{name} ({component} not installed)")
                continue
        unbuilt.append(entry)
    return component_absent, unbuilt


# Binaries the "tools" bucket (rocgdb/rocprof/rocprofv3 samples) invokes. They
# ship only when the ROCm install carries the debugger + profiler artifact,
# which the nightly install (COMMON_FLAGS in e2e-tests.yml) does not pull today.
_TOOLS_BINARIES = ("rocgdb", "rocprof", "rocprofv3")

# The rocprofiler-sdk API samples abort at runtime unless the profiler runtime
# data is installed -- specifically the metrics config that ships with the
# --rocprofiler-sdk artifact (rocprofiler-sdk + aqlprofile + rocprofiler-sdk_run).
# Probe for this file to gate the "profiler_sdk" bucket.
_PROFILER_SDK_RUNTIME_FILE = "share/rocprofiler-sdk/config.yaml"


@pytest.mark.runtime.medium
@pytest.mark.parametrize(("category", "pattern"), _CATEGORIES, ids=[c[0] for c in _CATEGORIES])
def test_rocm_examples(
    target_executor, ld_path: dict, rock_dir: str, rocm_examples_build_dir: str, category: str, pattern: str
):
    """Run one rocm-examples CTest category and assert it is fully green."""
    ld = ld_path["LD_LIBRARY_PATH"]
    rocm_bin = f"{rock_dir}/bin"

    # Gate the env-dependent "tools" bucket: run it only when the debugger/
    # profiler binaries are actually present in the ROCm artifact, otherwise skip
    # with a message naming the artifact to add -- so it is a documented gate,
    # not a permanent red. Enable it by installing the rocgdb + rocprofiler
    # component (extend COMMON_FLAGS in .github/workflows/e2e-tests.yml).
    if category == "tools":
        probe = target_executor.run(
            f"export PATH={rocm_bin}:$PATH; "
            + "; ".join(f"command -v {b} >/dev/null 2>&1 || exit 1" for b in _TOOLS_BINARIES),
            timeout=60,
        )
        if not probe.ok:
            pytest.skip(
                "rocm-examples 'tools' bucket needs "
                + "/".join(_TOOLS_BINARIES)
                + " from the ROCm debugger+profiler artifact (not in this install); add the "
                "rocgdb/rocprofiler component to COMMON_FLAGS in .github/workflows/e2e-tests.yml "
                "to enable it."
            )

    # Gate the profiler_sdk bucket: the rocprofiler-sdk samples build fine but
    # abort at runtime ("Metric file 'config.yaml' not found") unless the
    # profiler runtime data is installed. Skip (documented gate) when it is
    # absent; run and enforce when present.
    if category == "profiler_sdk":
        probe = target_executor.run(f"test -f {rock_dir}/{_PROFILER_SDK_RUNTIME_FILE}", timeout=60)
        if not probe.ok:
            pytest.skip(
                f"rocm-examples 'profiler_sdk' bucket needs the rocprofiler-sdk runtime data "
                f"({_PROFILER_SDK_RUNTIME_FILE}) from the --rocprofiler-sdk artifact (not in this "
                "install); add --rocprofiler-sdk to COMMON_FLAGS in .github/workflows/e2e-tests.yml "
                "to enable it."
            )

    result = target_executor.run(
        f"env PATH={rocm_bin}:$PATH LD_LIBRARY_PATH={ld} ROCM_PATH={rock_dir} "
        f"ctest --test-dir {rocm_examples_build_dir} --output-on-failure -R {pattern!r} -E {_KNOWN_FAILING!r}",
        timeout=7200,
    )
    combined = result.stdout + result.stderr
    if "No tests were found" in combined:
        pytest.skip(f"rocm-examples category {category!r}: no matching tests in this build")

    if result.ok and "100% tests passed" in result.stdout:
        return

    # Not fully green. The run is accepted only when every failure is a "Not Run"
    # sample whose optional component this install lacks.
    not_run, real_failures = _partition_ctest_failures(result.stdout)
    component_absent, unbuilt = _split_not_run(target_executor, rock_dir, not_run)
    accepted = bool(component_absent) and not real_failures and not unbuilt and "tests passed" in result.stdout
    assert accepted, (
        f"rocm-examples category {category!r} CTest not fully green (exit={result.exit_code}):\n"
        + (f"configured but not built: {', '.join(unbuilt)}\n" if unbuilt else "")
        + (f"optional component not installed: {', '.join(component_absent)}\n" if component_absent else "")
        + _ctest_summary(result.stdout)
    )
    warnings.warn(
        f"rocm-examples category {category!r}: not run because a component is not installed: "
        + ", ".join(component_absent),
        stacklevel=2,
    )


@pytest.mark.ci.weekly
@pytest.mark.runtime.medium
def test_rocm_examples_full(target_executor, ld_path: dict, rock_dir: str, rocm_examples_full_build_dir: str):
    """Run every rocm-examples CTest test, RPP examples included.

    It runs plain ``ctest --output-on-failure`` over the whole build, so
    there is no category split, no known-failing exclusion and no gate for the tools
    or profiler samples here: a sample that cannot run on this install fails. As in
    the categories, a "Not Run" sample is accepted only when its optional component
    is not installed.
    """
    ld = ld_path["LD_LIBRARY_PATH"]
    rocm_bin = f"{rock_dir}/bin"
    result = target_executor.run(
        f"env PATH={rocm_bin}:$PATH LD_LIBRARY_PATH={ld} ROCM_PATH={rock_dir} "
        f"ctest --test-dir {rocm_examples_full_build_dir} --output-on-failure",
        timeout=7200,
    )
    assert (
        "No tests were found" not in result.stdout + result.stderr
    ), f"rocm-examples full build has no CTest tests:\n{(result.stdout + result.stderr)[-1500:]}"
    if result.ok and "100% tests passed" in result.stdout:
        return

    not_run, real_failures = _partition_ctest_failures(result.stdout)
    component_absent, unbuilt = _split_not_run(target_executor, rock_dir, not_run)
    accepted = bool(component_absent) and not real_failures and not unbuilt and "tests passed" in result.stdout
    assert accepted, (
        f"rocm-examples full CTest run not fully green (exit={result.exit_code}):\n"
        + (f"failed: {', '.join(real_failures)}\n" if real_failures else "")
        + (f"configured but not built: {', '.join(unbuilt)}\n" if unbuilt else "")
        + (f"optional component not installed: {', '.join(component_absent)}\n" if component_absent else "")
        + _ctest_summary(result.stdout)
    )
    warnings.warn(
        "rocm-examples full run: not run because a component is not installed: " + ", ".join(component_absent),
        stacklevel=2,
    )

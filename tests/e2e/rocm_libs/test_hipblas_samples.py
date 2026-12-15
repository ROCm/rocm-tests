# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_hipblas_samples.py -- hipBLAS sample binary validation.

Runs 12 hipBLAS example binaries and checks their output (stdout and stderr).
Binaries are resolved by ``hipblas_samples_bin_dir`` (defined in
``conftest.py``) in this priority order:

1. ``rock_dir/bin`` -- pre-installed via the ``hipblas-samples`` package.
2. A samples-only cmake build against the hipBLAS in ``rock_dir``, from a
   sparse clone of ``ROCm/rocm-libraries`` at the installed ROCm's commit.
"""

from __future__ import annotations

import os
import re

import pytest

from framework.plugins.os_deps_plugin import OS_DEPS

# The Fortran samples need a Fortran compiler for the source build.
__OS_DEPS__ = OS_DEPS({"apt": "gfortran", "dnf": "gcc-gfortran", "yum": "gcc-gfortran", "zypper": "gcc-fortran"})

# ---------------------------------------------------------------------------
# Sample binary definitions: (binary_name, pass_token, fail_token)
#
# Every sample must exit 0. Tokens are regexes searched in stdout + stderr.
# Samples that report a relative error carry a fail_token and also fail on
# crash text (see _crash_reason).
# ---------------------------------------------------------------------------

_SAMPLES: list[tuple[str, str, str | None]] = [
    ("hipblas-example-bfdot-hip-bfloat16", "BFDOT TEST PASSES", None),
    ("hipblas-example-gemmEx-fortran", "GEMMEX TEST PASS", None),
    ("hipblas-example-c", "SSCAL TEST PASSES", None),
    ("hipblas-example-gemmEx", "PASS: max_relative_error =", "FAIL: max_relative_error ="),
    ("hipblas-example-hgemm-half", "PASS: max_relative_error =", "FAIL: max_relative_error ="),
    ("hipblas-example-hip-complex-her2", "PASS", None),
    ("hipblas-example-scal-ex", "SCALEX TEST PASSES", None),
    ("hipblas-example-sgemm", "PASS: max_relative_error =", "FAIL: max_relative_error ="),
    ("hipblas-example-sgemm-strided-batched", "PASS: max_relative_error =", "FAIL: max_relative_error ="),
    ("hipblas-example-sscal", "SSCAL TEST PASSES", None),
    ("hipblas-example-sscal-fortran", "SSCAL TEST PASS", None),
    ("hipblas-example-strmm", "PASS: max_relative_error =", "FAIL: max_relative_error ="),
]

# Exit codes for a signal (shell 128+N or Python -N) or command not found.
_CRASH_EXIT_CODES = {
    139: "segmentation fault",
    -11: "segmentation fault",
    134: "abort",
    -6: "abort",
    143: "SIGTERM",
    -15: "SIGTERM",
    137: "SIGKILL",
    -9: "SIGKILL",
    130: "SIGINT",
    -2: "SIGINT",
    127: "command not found",
}
_CRASH_TEXT = ("core dumped", "Aborted", "Segmentation fault", "No such file or directory", "EXIT_CODE=134")


def _crash_reason(exit_code: int, output: str) -> str | None:
    """Return why the run counts as a crash, or None."""
    if exit_code in _CRASH_EXIT_CODES:
        return f"exit {exit_code} ({_CRASH_EXIT_CODES[exit_code]})"
    for text in _CRASH_TEXT:
        if re.search(text, output, flags=re.IGNORECASE):
            return f"'{text}' in output"
    return None


@pytest.mark.runtime.fast  # type: ignore[attr-defined]
@pytest.mark.parametrize(
    ("binary_name", "pass_token", "fail_token"),
    _SAMPLES,
    ids=[s[0] for s in _SAMPLES],
)
def test_hipblas_sample(
    hipblas_samples_bin_dir: str,
    target_executor,
    ld_path: dict,
    binary_name: str,
    pass_token: str,
    fail_token: str | None,
):
    """Run a single hipBLAS sample binary; it must exit 0 and print its pass token."""
    ld = ld_path["LD_LIBRARY_PATH"]
    binary = os.path.join(hipblas_samples_bin_dir, binary_name)
    result = target_executor.run(
        f"env LD_LIBRARY_PATH={ld} {binary}",
        timeout=300.0,
    )
    output = (result.stdout or "") + (result.stderr or "")
    details = f"exit={result.exit_code}\noutput:\n{output[:2000]}"
    crash = _crash_reason(result.exit_code, output)
    assert result.exit_code == 0, f"{binary_name}: {crash or 'non-zero exit'}; {details}"
    assert re.search(pass_token, output), f"{binary_name}: expected '{pass_token}' in output; {details}"
    if fail_token is not None:
        assert not re.search(fail_token, output), f"{binary_name}: failure token '{fail_token}' found; {details}"
        assert crash is None, f"{binary_name}: {crash}; {details}"

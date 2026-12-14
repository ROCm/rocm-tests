# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_bf16_topk_compile_matrix.py -- hipcc backend coverage for __hip_bfloat16 ordered
comparisons under a top-K partial-selection-sort pattern.

Validates:
    1. hipcc compiles all six ordered floating-point comparison operators
       (<, >, <=, >=, ==, !=) on __hip_bfloat16 and __hip_bfloat162 cleanly, for
       every supported --offload-arch and every -O optimization level.
    2. A top-K partial-selection-sort kernel templated on a comparator functor --
       the structural shape that keeps bf16 SETCC nodes live under aggressive
       optimization -- compiles cleanly at every opt level.
    3. hipcc never emits an AMDGPU backend codegen diagnostic (a missing
       ordered-SETCC legalization rule for the native __bf16 type manifests as
       "Cannot select" / "fatal error: error in backend" / "LLVM ERROR" /
       "unable to legalize instruction" / "cannot lower"), whether or not it
       also returns a non-zero exit code.

Compile-only (hw.cpu_only): the backend selection/legalization issue under test
is purely a compile-time codegen concern, so this test overrides the compiler
area's default hw.gpu profile marker with hw.cpu_only and runs through
cpu_executor -- no GPU device or GPU allocation is required.

Intentional deviations from interactive/manual usage of this reproducer:
    - This test requires --gpu-arch from pytest CLI and compiles only that
      single architecture across all optimization levels.
    - A cell whose non-zero exit is not a backend-codegen diagnostic (for
      example an --offload-arch not supported by the installed hipcc) is
      skipped rather than failed; set ROCM_TEST_BF16_TOPK_STRICT=0 to opt in
      to that behavior (default "1": such a cell still fails).

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/compiler/:
    layer.runtime, ci.comprehensive, e2e.stack, os.linux

Explicit markers:
    hw.cpu_only (overrides profile hw.gpu), os.both (overrides profile os.linux),
    runtime.medium
"""

import os
import shlex
import subprocess

import pytest

# -O optimization levels covered by this backend-codegen regression matrix.
_OPT_LEVELS = ["-O0", "-O1", "-O2", "-O3", "-Os", "-Ofast"]

# AMDGPU backend codegen-failure signatures. Any of these appearing in hipcc's
# combined stdout/stderr -- even alongside a zero exit code -- is a regression.
_BACKEND_BUG_PATTERNS = (
    "fatal error: error in backend",
    "Cannot select",
    "LLVM ERROR",
    "unable to legalize instruction",
    "fatal: cannot lower",
)

# "1" (default): a non-zero exit that is not a backend-codegen diagnostic still
# fails the cell. "0": treat it as a SKIP (e.g. an arch unsupported by this
# hipcc build).
_STRICT = os.environ.get("ROCM_TEST_BF16_TOPK_STRICT", "1") != "0"

# Generous per-cell ceiling: compiling one small, non-linked translation unit
# should take a few seconds; this only guards against a genuinely hung hipcc.
_PER_CELL_TIMEOUT_SECS = 120.0
_MAX_DIAG_CHARS = 2000


def _contains_backend_codegen_failure(output: str) -> bool:
    """Return True when output contains known backend failure signatures."""
    lowered = output.lower()
    return any(pattern.lower() in lowered for pattern in _BACKEND_BUG_PATTERNS)


@pytest.fixture(scope="module")
def bf16_topk_target_arch(gpu_arch: str | None) -> str:
    """Return normalized arch from --gpu-arch (required for this test)."""
    if not gpu_arch:
        pytest.skip("test_bf16_topk_compile_matrix requires --gpu-arch; skipping.")
    return gpu_arch.strip().lower()


def _shell_quote(path: str, platform_name: str) -> str:
    """Return a shell-safe quoted path for the host platform."""
    if platform_name == "windows":
        return subprocess.list2cmdline([path])
    return shlex.quote(path)


@pytest.mark.hw.cpu_only
@pytest.mark.os.both
@pytest.mark.runtime.medium
@pytest.mark.parametrize("opt", _OPT_LEVELS, ids=_OPT_LEVELS)
def test_bf16_topk_compile_matrix(
    cpu_executor,
    platform_name: str,
    bf16_topk_target_arch: str,
    bf16_topk_hipcc_path: str,
    bf16_topk_hip_source: str,
    opt: str,
):
    """Compile-only hipcc invocation for one (--offload-arch, -O level) cell.

    Compile-only (-c, output discarded to /dev/null or NUL): the regression
    under test is a backend codegen/legalization issue, independent of linking
    or GPU execution.
    """
    hipcc = _shell_quote(bf16_topk_hipcc_path, platform_name)
    source = _shell_quote(bf16_topk_hip_source, platform_name)
    arch = _shell_quote(bf16_topk_target_arch, platform_name)
    null_sink = "NUL" if platform_name == "windows" else "/dev/null"
    result = cpu_executor.run(
        f"{hipcc} -c -x hip {source} -o {null_sink} --offload-arch={arch} {opt}",
        timeout=_PER_CELL_TIMEOUT_SECS,
    )
    combined = f"{result.stdout}\n{result.stderr}"
    excerpt = combined[:_MAX_DIAG_CHARS]

    assert not _contains_backend_codegen_failure(combined), (
        f"hipcc emitted an AMDGPU backend codegen diagnostic for {bf16_topk_target_arch} {opt} "
        f"(exit={result.exit_code}):\n{excerpt}"
    )

    if not result.ok:
        if _STRICT:
            pytest.fail(
                f"hipcc failed for {bf16_topk_target_arch} {opt} with a non-backend-codegen error "
                f"(exit={result.exit_code}):\n{excerpt}"
            )
        pytest.skip(
            f"{bf16_topk_target_arch} {opt}: non-backend-codegen compile failure (exit={result.exit_code}); "
            "treated as SKIP because ROCM_TEST_BF16_TOPK_STRICT=0"
        )

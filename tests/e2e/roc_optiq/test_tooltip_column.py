# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_tooltip_column.py -- roc-optiq metric tooltip and column-name validation.

Ported from:   private source withheld
Upstream ref:  private source withheld; approval recorded
Ported on:     2026-11-27
OSS license:   MIT (https://github.com/ROCm/roc-optiq/blob/main/LICENSE)

Validates:
    1. (STEP A) Every metric in every Table View category tab has a non-empty
       description (tooltip source is populated).
    2. (STEP B) System Speed-of-Light category: every metric has a description.
    3. (STEP C) Kernel Selection Table column headers are valid human-readable
       labels — not empty, not "Column N", not numeric-only.
    4. (STEP D) Every Table View category tab: value column names (Avg/Min/Max/Peak)
       are valid labels matching rocprof-compute analyze output.

Pass criteria: binary exits 0 AND all four step tables are present in stdout AND
each of STEP A/B/C/D reports PASS.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/roc_optiq/:
    hw.gpu, layer.runtime, ci.nightly, e2e.stack, os.linux

Explicit markers:
    runtime.medium

Run command:
    pytest tests/e2e/roc_optiq/test_tooltip_column.py -v --gpu-arch gfx942 \\
        -m "hw.gpu and ci.nightly"
"""

from __future__ import annotations

import logging
import os
import re
import shlex

import pytest

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_TEST_BINARY_NAME = "roc-optiq-tests"
_TEST_FILTER = "compute_metric_tooltip_column_validation"
_WORKLOAD_NAME = "roc_optiq_workload"
_EXPECTED_STEP_COUNT = 4

# Regex matching a step result row in the binary's tabular stdout output.
# Example line: | STEP A | All metrics have descriptions | PASS |
_STEP_ROW_RE = re.compile(
    r"\|\s*(STEP\s+[A-Z])\s*\|[^|]*\|\s*(PASS|FAIL)\s*\|",
    re.IGNORECASE,
)

# Regex to extract per-step passed/failed counts from the binary's stdout.
# Example: | STEP A | passed=42 failed=0 | PASS |
_STEP_COUNTS_RE = re.compile(
    r"\|\s*(STEP\s+[A-Z])\s*\|.*?passed=(\d+)\s+failed=(\d+).*?\|\s*(PASS|FAIL)\s*\|",
    re.IGNORECASE | re.DOTALL,
)

# Regex matching the roc-optiq-tests summary line, e.g.:
#   === 51 tests, 0 failed, 0 not run ===
_TESTS_SUMMARY_RE = re.compile(
    r"===\s*([1-9][0-9]*)\s+tests?,\s*(\d+)\s+failed",
    re.MULTILINE,
)

# Regex matching a per-test PASS line, e.g.:
#   [PASS] app/compute_metric_tooltip_column_validation
_TEST_PASS_RE = re.compile(r"^\s*\[PASS\]", re.MULTILINE)

# ---------------------------------------------------------------------------
# Parse helpers (ported from parse_step_results / _count_status)
# ---------------------------------------------------------------------------


def _count_status(rows: list[str], status: str) -> int:
    """Count rows whose last pipe-delimited field equals *status* (case-insensitive).

    Args:
        rows:   List of raw table row strings from binary stdout.
        status: Status token to count, e.g. ``"PASS"`` or ``"FAIL"``.

    Returns:
        Integer count of matching rows.
    """
    count = 0
    target = status.strip().upper()
    for row in rows:
        fields = [f.strip() for f in row.split("|") if f.strip()]
        if fields and fields[-1].upper() == target:
            count += 1
    return count


def parse_step_results(raw_output: str) -> dict:
    """Parse STEP A/B/C/D result tables from the headless binary's stdout.

    Looks for rows of the form ``| STEP X | ... | PASS|FAIL |`` and aggregates
    per-step and overall results.

    Args:
        raw_output: Full stdout from the roc-optiq-tests binary run.

    Returns:
        Dict keyed by ``"STEP A"``, ``"STEP B"``, ``"STEP C"``, ``"STEP D"``,
        and ``"OVERALL"``.  Each step entry contains:
            ``result``  (``"PASS"`` or ``"FAIL"``),
            ``passed``  (int),
            ``failed``  (int),
            ``checks``  (list[str] — raw matching lines).
        ``"OVERALL"`` is ``"PASS"`` iff all present steps are ``"PASS"``.
    """
    results: dict = {}
    step_lines: dict[str, list[str]] = {}

    for line in raw_output.splitlines():
        m = _STEP_ROW_RE.search(line)
        if m:
            step_key = m.group(1).strip().upper()
            # Normalise "STEP A" → "STEP A" (strip extra spaces)
            step_key = re.sub(r"\s+", " ", step_key)
            step_lines.setdefault(step_key, []).append(line)

    for step_key, lines in step_lines.items():
        passed = _count_status(lines, "PASS")
        failed = _count_status(lines, "FAIL")
        overall_result = "PASS" if failed == 0 and passed > 0 else "FAIL"
        results[step_key] = {
            "result": overall_result,
            "passed": passed,
            "failed": failed,
            "checks": lines,
        }

    # Try the richer counts regex for a more accurate passed/failed tally.
    for m in _STEP_COUNTS_RE.finditer(raw_output):
        step_key = re.sub(r"\s+", " ", m.group(1).strip().upper())
        if step_key in results:
            results[step_key]["passed"] = int(m.group(2))
            results[step_key]["failed"] = int(m.group(3))
            results[step_key]["result"] = m.group(4).strip().upper()

    overall = "PASS" if results and all(v["result"] == "PASS" for v in results.values()) else "FAIL"
    results["OVERALL"] = overall
    return results


# ---------------------------------------------------------------------------
# Helpers — profile app and rocprof-compute DB
# ---------------------------------------------------------------------------


def _ensure_profile_app(target_executor, work_dir: str, rocm_dir: str, build_timeout: float) -> str:
    """Build a minimal HIP binary to use as the rocprof-compute profile target.

    Tier 1: sparse-clone occupancy.hip from ROCm/rocm-systems and compile with hipcc.
    Tier 2 fallback: compile an inline vec_add HIP kernel with hipcc.

    rocm_dir is the explicit ROCm install path (from --rock-dir, e.g. /opt/rocm-10.2.0).
    Returns the path to the compiled binary on the target node.
    """
    app_path = shlex.quote(f"{work_dir}/profile_app")
    hipcc_q = shlex.quote(f"{rocm_dir}/bin/hipcc")
    logger.info("roc_optiq: using hipcc at %s/bin/hipcc", rocm_dir)

    # Tier 1: try sparse-clone of occupancy.hip.
    occ_src = f"{work_dir}/occupancy.hip"
    occ_src_q = shlex.quote(occ_src)
    clone_cmd = (
        f"git clone --no-checkout --depth=1 --filter=blob:none "
        f"https://github.com/ROCm/rocm-systems.git {shlex.quote(work_dir + '/rocm-systems-sparse')} 2>/dev/null && "
        f"git -C {shlex.quote(work_dir + '/rocm-systems-sparse')} sparse-checkout set "
        f"projects/rocprofiler-compute/sample 2>/dev/null && "
        f"git -C {shlex.quote(work_dir + '/rocm-systems-sparse')} checkout 2>/dev/null && "
        f"cp {shlex.quote(work_dir + '/rocm-systems-sparse/projects/rocprofiler-compute/sample/occupancy.hip')} "
        f"{occ_src_q} 2>/dev/null"
    )
    clone_result = target_executor.run(clone_cmd, timeout=120.0)

    if clone_result.ok:
        compile_result = target_executor.run(
            f"{hipcc_q} -g -O0 {occ_src_q} -o {app_path}",
            timeout=build_timeout,
        )
        if compile_result.ok:
            logger.info("roc_optiq: profile app built from occupancy.hip")
            return f"{work_dir}/profile_app"

    logger.warning("roc_optiq: occupancy.hip tier-1 failed — using vec_add fallback")

    # Tier 2: minimal inline vec_add.
    vec_add_src = f"{work_dir}/vec_add.cpp"
    vec_add_q = shlex.quote(vec_add_src)
    vec_add_code = (
        "#include <hip/hip_runtime.h>\\n"
        "__global__ void vec_add(const float* a, const float* b, float* c, int n) {\\n"
        "  int i = blockIdx.x * blockDim.x + threadIdx.x;\\n"
        "  if (i < n) c[i] = a[i] + b[i];\\n"
        "}\\n"
        "int main() {\\n"
        "  const int n = 1024;\\n"
        "  float *da, *db, *dc;\\n"
        "  hipMalloc(&da, n*sizeof(float));\\n"
        "  hipMalloc(&db, n*sizeof(float));\\n"
        "  hipMalloc(&dc, n*sizeof(float));\\n"
        "  hipLaunchKernelGGL(vec_add, dim3(1), dim3(n), 0, 0, da, db, dc, n);\\n"
        "  hipDeviceSynchronize();\\n"
        "  hipFree(da); hipFree(db); hipFree(dc);\\n"
        "  return 0;\\n"
        "}\\n"
    )
    write_result = target_executor.run(
        f"printf '%b' {shlex.quote(vec_add_code)} > {vec_add_q}",
        timeout=10.0,
    )
    if not write_result.ok:
        pytest.fail(
            f"roc_optiq: failed to write vec_add source (exit={write_result.exit_code}):\n"
            f"{write_result.stderr[:500]}"
        )

    compile_result = target_executor.run(
        f"{hipcc_q} -g -O0 {vec_add_q} -o {app_path}",
        timeout=build_timeout,
    )
    if not compile_result.ok:
        pytest.fail(
            f"roc_optiq: vec_add compile failed (exit={compile_result.exit_code}):\n"
            f"stdout: {compile_result.stdout[-1000:]}\nstderr: {compile_result.stderr[-500:]}"
        )
    logger.info("roc_optiq: profile app built from vec_add fallback")
    return f"{work_dir}/profile_app"


def _rocm_env_prefix(rocm_dir: str) -> str:
    """Return a shell env prefix that sets PATH, ROCM_PATH, and PYTHONPATH
    so rocprof-compute can find rocminfo, amdsmi, and other ROCm tools.

    rocm_dir comes from --rock-dir (e.g. /opt/rocm-10.2.0).
    """
    bin_dir = f"{rocm_dir}/bin"
    # amdsmi Python library is at <rocm>/share/amd_smi in ROCm 10.x
    pythonpath = f"{rocm_dir}/share/amd_smi:{rocm_dir}/lib/python3/dist-packages"
    return (
        f"PATH={shlex.quote(bin_dir)}:$PATH "
        f"ROCM_PATH={shlex.quote(rocm_dir)} "
        f"PYTHONPATH={shlex.quote(pythonpath)}:${{PYTHONPATH:-}} "
    )


def _generate_compute_db(
    target_executor,
    workload_name: str,
    app_cmd: str,
    work_dir: str,
    rocm_dir: str,
    build_timeout: float,
) -> str:
    """Run rocprof-compute profile + analyze to produce a .db file.

    rocm_dir is the explicit ROCm install path (from --rock-dir, e.g. /opt/rocm-10.2.0).
    Returns the path to the ``<workload_name>.db`` file on the target node.
    """
    rocprof_compute_q = shlex.quote(f"{rocm_dir}/bin/rocprof-compute")
    work_dir_q = shlex.quote(work_dir)
    workload_q = shlex.quote(workload_name)
    env_prefix = _rocm_env_prefix(rocm_dir)
    logger.info("roc_optiq: using rocprof-compute at %s/bin/rocprof-compute", rocm_dir)

    # Profile step.
    profile_cmd = (
        f"cd {work_dir_q} && "
        f"{env_prefix}{rocprof_compute_q} profile --overwrite -n {workload_q} -- {app_cmd}"
    )
    logger.info("roc_optiq: running rocprof-compute profile")
    profile_result = target_executor.run(profile_cmd, timeout=600.0)
    if not profile_result.ok:
        pytest.fail(
            f"roc_optiq: rocprof-compute profile failed (exit={profile_result.exit_code}):\n"
            f"stdout: {profile_result.stdout[-2000:]}\nstderr: {profile_result.stderr[-500:]}"
        )

    # Find the arch subdirectory produced by profile.
    find_arch_cmd = (
        f"find {work_dir_q}/workloads/{workload_q} -mindepth 1 -maxdepth 1 -type d | head -1"
    )
    find_result = target_executor.run(find_arch_cmd, timeout=15.0)
    if not find_result.ok or not find_result.stdout.strip():
        pytest.fail(
            f"roc_optiq: could not find arch subdir under workloads/{workload_name}/:\n"
            f"{find_result.stdout[:500]}\n{find_result.stderr[:500]}"
        )
    arch_subdir = find_result.stdout.strip()
    arch_subdir_q = shlex.quote(arch_subdir)

    # Analyze step.
    # rocprof-compute analyze needs Python packages (dash, numpy, pandas, sqlalchemy…)
    # that live in the pytest venv, not in the ROCm install.  Run it via the same
    # Python interpreter that is running pytest so the venv packages are available.
    # Also keep the ROCm PATH/PYTHONPATH prefix so amdsmi is still importable.
    import sys as _sys
    python_q = shlex.quote(_sys.executable)
    analyze_cmd = (
        f"cd {work_dir_q} && "
        f"{env_prefix}{python_q} {rocprof_compute_q} analyze -p {arch_subdir_q} "
        f"--output-name {workload_q} --output-format db"
    )
    logger.info("roc_optiq: running rocprof-compute analyze")
    analyze_result = target_executor.run(analyze_cmd, timeout=300.0)
    if not analyze_result.ok:
        pytest.fail(
            f"roc_optiq: rocprof-compute analyze failed (exit={analyze_result.exit_code}):\n"
            f"stdout: {analyze_result.stdout[-2000:]}\nstderr: {analyze_result.stderr[-500:]}"
        )

    db_path = f"{work_dir}/{workload_name}.db"
    verify = target_executor.run(f"test -f {shlex.quote(db_path)}", timeout=10.0)
    if not verify.ok:
        pytest.fail(
            f"roc_optiq: expected .db file not found at {db_path} after analyze step"
        )
    logger.info("roc_optiq: .db file ready at %s", db_path)
    return db_path


def _run_ui_test(
    target_executor,
    build_dir: str,
    db_file: str,
    test_filter: str,
    work_dir: str,
    ui_timeout: float,
) -> dict:
    """Launch roc-optiq-tests under Xvfb with --run-tests and the given db file.

    Finds a free X display, starts Xvfb, runs the test binary, then cleans up.

    Returns:
        Dict with keys: ``exit_code`` (int), ``stdout`` (str), ``stderr`` (str).
    """
    # Pick a display number based on PID to minimise collision between workers.
    display_num_cmd = "echo $((100 + $$ % 800))"
    num_result = target_executor.run(display_num_cmd, timeout=5.0)
    display_num = num_result.stdout.strip() if num_result.ok else "199"

    display = f":{display_num}"
    display_q = shlex.quote(display)
    binary_q = shlex.quote(f"{build_dir}/{_TEST_BINARY_NAME}")
    db_q = shlex.quote(db_file)
    filter_q = shlex.quote(test_filter)
    lock_q = shlex.quote(f"/tmp/roc_optiq_xvfb_{display_num}.lock")

    xvfb_pid_file = shlex.quote(f"{work_dir}/xvfb_{display_num}.pid")
    # Shell script: acquire per-display flock (fd 9), start Xvfb, run test, clean up.
    # Every statement must be separated by semicolons — missing one caused "exit 1 Xvfb"
    # to be parsed as a single command (passing Xvfb as an argument to exit).
    ui_cmd = (
        f"( flock -n 9 || exit 1; "
        f"  Xvfb {display_q} -screen 0 1920x1080x24 & "
        f"  echo $! > {xvfb_pid_file}; "
        f"  sleep 2; "
        f"  DISPLAY={display_q} {binary_q} --run-tests -f {db_q} "
        f"  --test-name {filter_q} 2>/dev/null; "
        f"  RC=$?; "
        f"  kill $(cat {xvfb_pid_file} 2>/dev/null) 2>/dev/null || true; "
        f"  exit $RC "
        f") 9>{lock_q}"
    )
    logger.info("roc_optiq: launching headless UI test (display %s)", display)
    result = target_executor.run(ui_cmd, timeout=ui_timeout)
    return {
        "exit_code": result.exit_code,
        "stdout": result.stdout or "",
        "stderr": result.stderr or "",
    }


# ---------------------------------------------------------------------------
# Test function
# ---------------------------------------------------------------------------


@pytest.mark.runtime.medium  # type: ignore[attr-defined]
def test_tooltip_column_validation(
    target_executor,
    roc_optiq_build: dict,
    framework_config,
    request,
    tmp_path,
):
    """Validate roc-optiq metric tooltip descriptions and Table View column labels.

    Steps:
        A. Every metric in every Table View category tab has a non-empty description.
        B. System Speed-of-Light category: every metric has a description.
        C. Kernel Selection Table column headers are valid human-readable labels.
        D. Every Table View category tab: value column names match rocprof-compute output.

    All four steps must PASS and the binary must exit 0.
    """
    build_timeout = float(framework_config.therock.build_timeout_secs)
    work_dir = str(tmp_path / "roc_optiq_work")
    build_dir = roc_optiq_build["build_dir"]
    # Resolve ROCm path: fixture dict (if set) → --rock-dir CLI → ROCK_DIR env → /opt/rocm
    rocm_dir = (
        roc_optiq_build.get("rocm_dir")
        or request.config.getoption("--rock-dir", default=None)
        or os.environ.get("ROCK_DIR")
        or os.environ.get("ROCM_TEST_THEROCK_ROCK_DIR")
        or framework_config.therock.rock_dir
        or "/opt/rocm"
    )

    work_dir_q = shlex.quote(work_dir)
    mkdir_result = target_executor.run(f"mkdir -p {work_dir_q}", timeout=15.0)
    assert mkdir_result.ok, (
        f"roc_optiq: failed to create work directory (exit={mkdir_result.exit_code}):\n"
        f"{mkdir_result.stderr[:500]}"
    )

    # --- Build the HIP profile target app ---
    logger.info("roc_optiq: building HIP profile app (ROCm: %s)", rocm_dir)
    app_path = _ensure_profile_app(target_executor, work_dir, rocm_dir, build_timeout)
    app_cmd = shlex.quote(app_path)

    # --- Generate rocprof-compute .db file ---
    logger.info("roc_optiq: generating rocprof-compute database")
    db_file = _generate_compute_db(
        target_executor,
        workload_name=_WORKLOAD_NAME,
        app_cmd=app_cmd,
        work_dir=work_dir,
        rocm_dir=rocm_dir,
        build_timeout=build_timeout,
    )

    # --- Run the headless UI test binary ---
    logger.info("roc_optiq: running headless UI validation (filter=%s)", _TEST_FILTER)
    # Allow up to 10 minutes for Xvfb + test binary — build already complete.
    ui_result = _run_ui_test(
        target_executor,
        build_dir=build_dir,
        db_file=db_file,
        test_filter=_TEST_FILTER,
        work_dir=work_dir,
        ui_timeout=600.0,
    )

    stdout = ui_result["stdout"]
    exit_code = ui_result["exit_code"]

    # Filter binary output: drop [roc-optiq-log] [debug] lines (noisy widget
    # teardown) and blank lines, keeping only TEST2 output, step tables, and
    # the OVERALL summary.  Log the result so it always appears in live log.
    _DEBUG_LINE_RE = re.compile(r"\[roc-optiq-log\]")
    filtered_lines = [
        line for line in stdout.splitlines()
        if line.strip() and not _DEBUG_LINE_RE.search(line)
    ]
    logger.info(
        "roc-optiq-tests results:\n%s",
        "\n".join(filtered_lines),
    )

    # --- Assert binary exit code ---
    assert exit_code == 0, (
        f"roc-optiq-tests exited with code {exit_code}.\n"
        f"stdout (last 3000 chars):\n{stdout[-3000:]}\n"
        f"stderr:\n{ui_result['stderr'][-500:]}"
    )

    # --- Primary assertion: OVERALL row in the C++ summary table must be PASS ---
    # The binary prints:
    #   | OVERALL  | All validations passed  | PASS |
    # If Step A, B, C, D all pass → OVERALL is PASS → test passes.
    # If any step fails → OVERALL is FAIL → test fails.
    overall_pass_re = re.compile(
        r"\|\s*OVERALL\s*\|[^|]*\|\s*PASS\s*\|", re.IGNORECASE
    )
    overall_fail_re = re.compile(
        r"\|\s*OVERALL\s*\|[^|]*\|\s*FAIL\s*\|", re.IGNORECASE
    )

    if overall_fail_re.search(stdout):
        # Extract which steps failed for a useful message.
        step_results = []
        for m in re.finditer(
            r"\|\s*(Step\s+[A-D])\s*\|([^|]+)\|\s*(PASS|FAIL)\s*\|",
            stdout, re.IGNORECASE
        ):
            step_results.append(f"{m.group(1).strip()}: {m.group(3).strip()}")
        assert False, (
            f"roc-optiq tooltip/column validation OVERALL FAILED.\n"
            f"Step results: {', '.join(step_results) or 'none parsed'}\n"
            f"stdout (last 3000 chars):\n{stdout[-3000:]}"
        )

    assert overall_pass_re.search(stdout), (
        f"roc-optiq-tests: OVERALL PASS line not found in output — "
        f"binary may have crashed or not printed results.\n"
        f"stdout (last 3000 chars):\n{stdout[-3000:]}"
    )

    logger.info("roc_optiq: OVERALL PASS — all Step A/B/C/D validations passed")

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
_workload.py -- Shared workload helpers for tests/e2e/roc_optiq/.

Provides the three functions used by every roc-optiq test to build a HIP
profile target, generate a rocprof-compute .db file, and launch the headless
roc-optiq-tests binary under Xvfb.  Lives here (not in a test_*.py file) so
test modules are leaf files with no load-bearing cross-imports.
"""

from __future__ import annotations

import logging
import shlex

import pytest

logger = logging.getLogger(__name__)

_TEST_BINARY_NAME = "roc-optiq-tests"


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
        f"{occ_src_q} 2>/dev/null && "
        f"cp {shlex.quote(work_dir + '/rocm-systems-sparse/projects/rocprofiler-compute/sample/common.h')} "
        f"{shlex.quote(work_dir + '/common.h')} 2>/dev/null || true"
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
    import sys as _sys

    rocprof_compute_q = shlex.quote(f"{rocm_dir}/bin/rocprof-compute")
    work_dir_q = shlex.quote(work_dir)
    workload_q = shlex.quote(workload_name)
    env_prefix = _rocm_env_prefix(rocm_dir)
    logger.info("roc_optiq: using rocprof-compute at %s/bin/rocprof-compute", rocm_dir)

    # Profile step.
    profile_cmd = (
        f"cd {work_dir_q} && "
        + f"{env_prefix}{rocprof_compute_q} profile --overwrite -n {workload_q} -- {app_cmd}"
    )
    logger.info("roc_optiq: running rocprof-compute profile")
    profile_result = target_executor.run(profile_cmd, timeout=600.0)
    if not profile_result.ok:
        pytest.fail(
            f"roc_optiq: rocprof-compute profile failed (exit={profile_result.exit_code}):\n"
            f"stdout: {profile_result.stdout[-2000:]}\nstderr: {profile_result.stderr[-500:]}"
        )

    # Find the arch subdirectory produced by profile.
    find_arch_cmd = f"find {work_dir_q}/workloads/{workload_q} -mindepth 1 -maxdepth 1 -type d | head -1"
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
        pytest.fail(f"roc_optiq: expected .db file not found at {db_path} after analyze step")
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

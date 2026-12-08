# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Fixtures for the HIP graph profiler wheel suite.

``wheel_job.py`` runs once per session on the GPU host: it installs the ROCm
torch and ``rocm[devel]`` wheels into a CPython 3.12 venv and runs
``suite/run_all.sh``. Each pytest case of the suite becomes one result named
by its node id (``<file>.py::<class>::<test>``), parsed from the run output:
PASSED passes, FAILED and XPASS fail, ERROR is a pytest error, SKIPPED and
XFAIL skip. A case missing from the output skips.

Setup is one result per stage (resolve_inputs, create_venv, wheel_select,
wheel_install, rocm_sdk, clone, test_dependencies, import_guard): the failing
stage is a pytest error, the others skip. Two verdict results follow:

- ``overall_status``: error when the suite times out (100 min by default),
  fails when the suite exits non-zero without a failing case.
- ``hip_graph_profiler_wheel``: when no case was parsed, fails on a non-zero
  exit or a crash and passes otherwise; an unexpected job failure is an error.

Each skips when it has nothing to report. Non-MI3xx platforms skip.
``ROCM_TEST_*`` overrides listed in ``wheel_job.py`` are passed to the GPU host;
``ROCM_TEST_IS_MI300X_A0=1`` treats the platform as MI3xx.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import shlex

import pytest

collect_ignore = ["suite"]

_DIR = pathlib.Path(__file__).resolve().parent
# wheel_job.py imports this from the same relative place on the GPU host.
_WHEELS_DIR = _DIR.parents[2] / "common" / "rocm_wheels"
_DEFAULT_TIMEOUT_MIN = "100"
# ROCM_TEST_HGP_TIMEOUT_MIN <= 0 lifts all job limits; this only bounds a stuck job.
_NO_CAP_S = 7 * 86400.0
_GUARD_S = 3600.0
_FORWARDED_ENV = (
    "ROCM_TEST_ROCM_VERSION",
    "ROCM_TEST_GPU_ARCH",
    "ROCM_TEST_TORCH_SERIES",
    "ROCM_TEST_TORCH_INDEX_URL",
    "ROCM_TEST_ROCM_INDEX_URL",
    "ROCM_TEST_HGP_TIMEOUT_MIN",
    "ROCM_TEST_HGP_SINGLE_TEST_FILE",
    "ROCM_TEST_HGP_HTML",
    "PYTHON312_TARBALL_URL",
)
_STAGES = (
    "resolve_inputs",
    "create_venv",
    "wheel_select",
    "wheel_install",
    "rocm_sdk",
    "clone",
    "test_dependencies",
    "import_guard",
)
_VERDICTS = ("overall_status", "hip_graph_profiler_wheel")

# MI3xx: first GPU agent gfx942/gfx950, a known first-GPU marketing name, an MI300A CPU, or the amd-smi ASIC name.
_MI3XX_GFX = ("gfx942", "gfx950")
_MI3XX_NAME_RES = tuple(
    re.compile(rf"AMD\s*Instinct\s*{name}", re.IGNORECASE)
    for name in ("MI308X", "MI300A", "MI300X", "MI325X", "MI355X", "MI375X?")
)
_ASIC_NAMES_WITH_GPU_NAME = ("MI308X", "MI325X", "MI355X", "MI375")
_ASIC_NAMES = ("MI300X", "MI300X-O")

# Node ids of the 67 suite cases, in run_all.sh order.
_CASES = (
    "test_graph_profiling.py::TestGraphReplayUnderProfiling::test_graph_replay_completes_with_profiling",
    "test_graph_profiling.py::TestGraphReplayUnderProfiling::test_profiler_artifacts_are_parsable",
    "test_graph_profiling.py::TestGraphReplayUnderProfiling::test_no_watchdog_trigger_during_replay",
    "test_graph_profiling.py::TestGraphReplayUnderProfiling::test_iteration_time_comparable_across_steps",
    "test_graph_profiling.py::TestProfilerGraphBlocker::test_exact_repro_config_bfloat16",
    "test_graph_profiling.py::TestProfilerGraphBlocker::test_profiling_without_graph_baseline",
    "test_graph_profiling.py::TestProfilerGraphBlocker::test_graph_without_profiling_baseline",
    "test_fusion_toggles.py::TestFusionToggleGraph::test_fusion_combo_completes_with_profiling[bn=False_convact=False_linact=False]",
    "test_fusion_toggles.py::TestFusionToggleGraph::test_fusion_combo_completes_with_profiling[bn=False_convact=False_linact=True]",
    "test_fusion_toggles.py::TestFusionToggleGraph::test_fusion_combo_completes_with_profiling[bn=False_convact=True_linact=False]",
    "test_fusion_toggles.py::TestFusionToggleGraph::test_fusion_combo_completes_with_profiling[bn=False_convact=True_linact=True]",
    "test_fusion_toggles.py::TestFusionToggleGraph::test_fusion_combo_completes_with_profiling[bn=True_convact=False_linact=False]",
    "test_fusion_toggles.py::TestFusionToggleGraph::test_fusion_combo_completes_with_profiling[bn=True_convact=False_linact=True]",
    "test_fusion_toggles.py::TestFusionToggleGraph::test_fusion_combo_completes_with_profiling[bn=True_convact=True_linact=False]",
    "test_fusion_toggles.py::TestFusionToggleGraph::test_fusion_combo_completes_with_profiling[bn=True_convact=True_linact=True]",
    "test_fusion_toggles.py::TestFusionToggleGraph::test_all_fusions_enabled",
    "test_fusion_toggles.py::TestFusionToggleGraph::test_no_fusions_enabled",
    "test_fusion_toggles.py::TestHeavyBatchFusion::test_attention_fusion_50_iterations",
    "test_fusion_toggles.py::TestHeavyBatchFusion::test_transformer_fusion_heavy_replay",
    "test_fusion_toggles.py::TestHeavyBatchFusion::test_mixed_conv_attention_fusion",
    "test_high_freq_capture.py::TestHighFreqCapture::test_100_capture_replay_cycles",
    "test_high_freq_capture.py::TestHighFreqCapture::test_200_capture_replay_cycles_stress",
    "test_high_freq_capture.py::TestHighFreqCapture::test_no_progressive_slowdown",
    "test_high_freq_capture.py::TestHighFreqCapture::test_profiler_markers_consistent_across_cycles",
    "test_high_freq_capture.py::TestHighFreqCapture::test_multi_replay_per_capture",
    "test_signal_dependency_stress.py::TestSignalDependencyCycle::test_multi_stream_event_dependencies",
    "test_signal_dependency_stress.py::TestSignalDependencyCycle::test_reverse_ordered_event_waits",
    "test_signal_dependency_stress.py::TestSignalDependencyCycle::test_many_streams_event_fan_out",
    "test_signal_dependency_stress.py::TestSignalDependencyCycle::test_graph_capture_with_multi_stream_sync",
    "test_signal_dependency_stress.py::TestSignalDependencyCycle::test_no_hard_hang_on_risky_ordering",
    "test_signal_dependency_stress.py::TestSignalPoolStress::test_varying_signal_pool_sizes[8]",
    "test_signal_dependency_stress.py::TestSignalPoolStress::test_varying_signal_pool_sizes[64]",
    "test_signal_dependency_stress.py::TestSignalPoolStress::test_varying_signal_pool_sizes[256]",
    "test_signal_dependency_stress.py::TestSignalPoolStress::test_varying_signal_pool_sizes[1024]",
    "test_signal_dependency_stress.py::TestSignalPoolStress::test_small_pool_no_starvation",
    "test_signal_dependency_stress.py::TestSignalPoolStress::test_large_pool_no_regression",
    "test_signal_dependency_stress.py::TestSignalPoolStress::test_pool_stress_with_many_streams",
    "test_batch_backend_variants.py::TestBatchSizeSensitivity::test_graph_profiling_across_batch_sizes[1]",
    "test_batch_backend_variants.py::TestBatchSizeSensitivity::test_graph_profiling_across_batch_sizes[2]",
    "test_batch_backend_variants.py::TestBatchSizeSensitivity::test_graph_profiling_across_batch_sizes[8]",
    "test_batch_backend_variants.py::TestBatchSizeSensitivity::test_profiler_completeness_per_batch_size[1]",
    "test_batch_backend_variants.py::TestBatchSizeSensitivity::test_profiler_completeness_per_batch_size[2]",
    "test_batch_backend_variants.py::TestBatchSizeSensitivity::test_profiler_completeness_per_batch_size[8]",
    "test_batch_backend_variants.py::TestBatchSizeSensitivity::test_batch_size_1_minimal_topology",
    "test_batch_backend_variants.py::TestBatchSizeSensitivity::test_batch_size_8_larger_topology",
    "test_batch_backend_variants.py::TestBackendVariants::test_flash_attention_toggle[True]",
    "test_batch_backend_variants.py::TestBackendVariants::test_flash_attention_toggle[False]",
    "test_batch_backend_variants.py::TestBackendVariants::test_memory_efficient_attention_toggle[True]",
    "test_batch_backend_variants.py::TestBackendVariants::test_memory_efficient_attention_toggle[False]",
    "test_batch_backend_variants.py::TestBackendVariants::test_aiter_backend_toggle[0]",
    "test_batch_backend_variants.py::TestBackendVariants::test_aiter_backend_toggle[1]",
    "test_batch_backend_variants.py::TestBackendVariants::test_all_backends_sequential",
    "test_capture_abort_watchdog.py::TestCaptureAbort::test_invalid_op_aborts_capture_cleanly",
    "test_capture_abort_watchdog.py::TestCaptureAbort::test_subsequent_capture_succeeds_after_abort",
    "test_capture_abort_watchdog.py::TestCaptureAbort::test_no_lingering_signals_after_abort",
    "test_capture_abort_watchdog.py::TestCaptureAbort::test_repeated_abort_recovery_cycles",
    "test_capture_abort_watchdog.py::TestWatchdogTimeout::test_system_remains_responsive_under_load",
    "test_capture_abort_watchdog.py::TestWatchdogTimeout::test_concurrent_streams_no_indefinite_hang",
    "test_capture_abort_watchdog.py::TestWatchdogTimeout::test_graceful_timeout_with_artificial_cpu_delay",
    "test_capture_abort_watchdog.py::TestWatchdogTimeout::test_rapid_sync_cycles_no_queue_stuck",
    "test_capture_abort_watchdog.py::TestWatchdogTimeout::test_mixed_graph_eager_with_profiling",
    "test_e2e_pipeline.py::TestE2EPipeline::test_full_training_pipeline_with_graph_and_profiling",
    "test_e2e_pipeline.py::TestE2EPipeline::test_inference_pipeline_with_graph_capture",
    "test_e2e_pipeline.py::TestE2EPipeline::test_pipeline_iteration_latency_stability",
    "test_e2e_pipeline.py::TestE2EPipeline::test_pipeline_profiling_off_baseline",
    "test_e2e_pipeline.py::TestE2EPipeline::test_a_b_comparison_framework",
    "test_e2e_pipeline.py::TestE2EPipeline::test_multi_dtype_pipeline",
)
_CASE_WITH_STATUS_RE = re.compile(
    r"(?P<testcase>[^\s]+\.py::[^\s]+)\s+(?P<status>PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b"
)
_CASE_ONLY_RE = re.compile(r"^(?P<testcase>[^\s]+\.py::[^\s]+)\s*$")
_STATUS_ONLY_RE = re.compile(r"\b(?P<status>PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\b")
_FAILED_SUMMARY_RE = re.compile(r"^FAILED\s+([^\s]+\.py::[^\s]+)\s*$", flags=re.MULTILINE)
_ERROR_SUMMARY_RE = re.compile(r"^ERROR\s+([^\s]+\.py::[^\s]+)\s*$", flags=re.MULTILINE)
_CRASH_MARKERS = ("Fatal Python error", "Segmentation fault", "core dumped")
_PRIORITY = {"ERROR": 4, "FAILED": 4, "XPASS": 4, "PASSED": 3, "SKIPPED": 2, "XFAIL": 2}
_FAILING = ("FAILED", "ERROR", "XPASS")

_RUN_KEY = pytest.StashKey[dict]()
_LOCK_DIR = pathlib.Path("output") / ".hip_graph_profiler_wheel"
# Shared by all xdist workers of one run, so the suite runs once per session.
_RUN_ID = os.environ.get("PYTEST_XDIST_TESTRUNUID") or str(os.getpid())


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    for name, values in (("hgp_case", _CASES), ("hgp_stage", _STAGES), ("hgp_verdict", _VERDICTS)):
        if name in metafunc.fixturenames:
            metafunc.parametrize(name, values, ids=values)


def parse_cases(text: str) -> dict[str, str]:
    """Case status from pytest -v output; a failing status outranks PASSED, which outranks a skip."""
    cases: dict[str, str] = {}

    def update(name: str, status: str) -> None:
        previous = cases.get(name)
        if previous is None or _PRIORITY[status] >= _PRIORITY[previous]:
            cases[name] = status

    pending = None
    for raw in text.splitlines():
        line = raw.strip()
        inline = _CASE_WITH_STATUS_RE.search(line)
        if inline:
            update(inline.group("testcase"), inline.group("status"))
            pending = None
            continue
        if pending:
            status = _STATUS_ONLY_RE.search(line)
            if status:
                update(pending, status.group("status"))
                pending = None
                continue
        only = _CASE_ONLY_RE.match(line)
        if only:
            pending = only.group("testcase")
    for name in _FAILED_SUMMARY_RE.findall(text):
        update(name, "FAILED")
    for name in _ERROR_SUMMARY_RE.findall(text):
        update(name, "ERROR")
    return cases


def _rocminfo_gpus(text: str) -> tuple[list[str], list[str]]:
    """``(gfx ids, marketing names)`` of the GPU agents, in rocminfo order."""
    ids: list[str] = []
    names: list[str] = []
    agent_id = agent_name = None
    for line in text.splitlines():
        match = re.match(r"^  Name:\s*(.+?)\s*$", line)
        if match:
            agent_id = match.group(1)
        match = re.match(r"^\s*Marketing Name:\s+(.+?)\s*$", line)
        if match:
            agent_name = match.group(1)
        if re.search(r"Device Type:\s+GPU", line):
            if agent_id:
                ids.append(agent_id)
            if agent_name:
                names.append(agent_name)
    return ids, names


def is_mi3xx(target_executor, rock_dir: str) -> bool:
    if os.environ.get("ROCM_TEST_IS_MI300X_A0", "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    rock = shlex.quote(rock_dir)
    ids, names = _rocminfo_gpus(target_executor.run(f"{rock}/bin/rocminfo", timeout=120.0).stdout or "")
    if ids and ids[0] in _MI3XX_GFX:
        return True
    if names and any(regex.search(names[0]) for regex in _MI3XX_NAME_RES):
        return True
    cpu = target_executor.run("lscpu | grep 'Model name:'", timeout=60.0).stdout or ""
    if re.search(r"MI300A", "".join(re.findall(r"Model name:\s*(.+)", cpu)[:1]), re.IGNORECASE):
        return True
    asic = re.findall(
        r"MARKET_NAME:\s*(.+)", target_executor.run(f"{rock}/bin/amd-smi static --asic", timeout=120.0).stdout or ""
    )
    asic_name = asic[0].strip() if asic else ""
    return asic_name in _ASIC_NAMES or (bool(names) and asic_name in _ASIC_NAMES_WITH_GPU_NAME)


def _outer_timeout() -> float:
    try:
        minutes = float(os.environ.get("ROCM_TEST_HGP_TIMEOUT_MIN", _DEFAULT_TIMEOUT_MIN))
    except ValueError:
        return _NO_CAP_S  # the job reports a bad value as a setup error
    return 2 * minutes * 60 + _GUARD_S if minutes > 0 else _NO_CAP_S


def _run_job(target_executor, rock_dir: str) -> dict:
    if not is_mi3xx(target_executor, rock_dir):
        return {"skip": "hip_graph_profiler_wheel is only supported on MI3xx platforms"}
    executor = next(iter(target_executor))
    job_dir = str(_DIR)
    if hasattr(executor, "upload_tree"):
        executor.upload_tree(str(_WHEELS_DIR))
        job_dir = str(executor.upload_tree(str(_DIR)))
    exports = [f"{name}={shlex.quote(os.environ[name])}" for name in _FORWARDED_ENV if name in os.environ]
    job, suite = shlex.quote(f"{job_dir}/wheel_job.py"), shlex.quote(f"{job_dir}/suite")
    command = " ".join(["env", *exports, "python3", job, shlex.quote(rock_dir), suite])
    try:
        result = target_executor.run(command, timeout=_outer_timeout())
        text = f"{result.stdout or ''}\n{result.stderr or ''}"
    except TimeoutError as error:
        text = f"HGP_JOB_ERROR\n{error}"
    setup = re.search(r"^HGP_SETUP_ERROR=(\S+)\n(.*)", text, re.MULTILINE | re.DOTALL)
    begin, end = text.find("HGP_RUN_BEGIN"), text.find("HGP_RUN_END")
    ran = begin >= 0
    output = text[begin:end] if ran and end > begin else text[begin:] if ran else ""
    exit_match = re.search(r"^HGP_RUN_EXIT=(-?\d+)$", text, re.MULTILINE)
    job_error = None
    if not setup and not exit_match and "HGP_RUN_TIMEOUT=" not in text:
        job_error = "\n".join(text.splitlines()[-40:])
    return {
        "skip": None,
        "stages": re.findall(r"^HGP_STAGE=(\S+)$", text, re.MULTILINE),
        "setup_stage": setup.group(1) if setup else None,
        "setup_error": setup.group(2).strip() if setup else None,
        "job_error": job_error,
        "ran": ran,
        "timed_out": "HGP_RUN_TIMEOUT=" in text,
        "exit": int(exit_match.group(1)) if exit_match else None,
        "cases": parse_cases(output),
        "crash": any(marker in output for marker in _CRASH_MARKERS),
    }


@pytest.fixture
def hgp_run(request: pytest.FixtureRequest, target_executor, rock_dir: str) -> dict:
    """Run the wheel job once per session (shared across xdist workers) and return its parsed result."""
    stash = request.config.stash
    if _RUN_KEY not in stash:
        from filelock import FileLock

        _LOCK_DIR.mkdir(parents=True, exist_ok=True)
        cache = _LOCK_DIR / f"run_{_RUN_ID}.json"
        with FileLock(str(_LOCK_DIR / f"run_{_RUN_ID}.lock")):
            if cache.exists():
                stash[_RUN_KEY] = json.loads(cache.read_text(encoding="utf-8"))
            else:
                stash[_RUN_KEY] = _run_job(target_executor, rock_dir)
                cache.write_text(json.dumps(stash[_RUN_KEY]), encoding="utf-8")
    run = stash[_RUN_KEY]
    if run["skip"]:
        pytest.skip(run["skip"])
    return run


@pytest.fixture
def hgp_stage_failure(hgp_run: dict, hgp_stage: str) -> None:
    """The failing setup stage is a pytest error; other stages skip."""
    if hgp_run["setup_stage"] == hgp_stage:
        pytest.fail(hgp_run["setup_error"], pytrace=False)
    pytest.skip(f"{hgp_stage} completed" if hgp_stage in hgp_run["stages"] else f"{hgp_stage} not reached")


@pytest.fixture
def hgp_case_failure(hgp_run: dict, hgp_case: str) -> str | None:
    """None for PASSED, a message for FAILED/XPASS; ERROR is a pytest error, SKIPPED/XFAIL skip."""
    status = hgp_run["cases"].get(hgp_case)
    if status is None:
        pytest.skip("not run: suite setup failed" if not hgp_run["ran"] else "not reported in the suite output")
    if status == "ERROR":
        pytest.fail(f"{hgp_case} error", pytrace=False)
    if status in ("SKIPPED", "XFAIL"):
        pytest.skip(f"{hgp_case} {status.lower()}")
    return f"{hgp_case} {status.lower()}" if status in _FAILING else None


def _overall_status(run: dict) -> str | None:
    cases = run["cases"]
    if run["timed_out"] or (run["job_error"] and cases):
        reason = (
            "Test command timed out or was aborted before completion"
            if run["timed_out"]
            else "Command exit code unavailable"
        )
        partial = f"; {len(cases)} testcase(s) parsed from partial output" if cases else ""
        pytest.fail(reason + partial, pytrace=False)
    extra = sorted(name for name, status in cases.items() if name not in _CASES and status in _FAILING)
    if extra:
        return "Failing testcase(s) outside the known case list: " + ", ".join(extra)
    if cases and run["exit"] != 0 and not any(status in _FAILING for status in cases.values()):
        return "Command exited non-zero but no failing testcase was parsed from output."
    pytest.skip("nothing to report")


def _suite_verdict(run: dict) -> str | None:
    if run["timed_out"] or run["cases"]:
        pytest.skip("nothing to report")
    if run["job_error"]:
        reason = "Command exit code unavailable" if run["ran"] else "wheel job failed"
        pytest.fail(f"{reason}:\n{run['job_error']}", pytrace=False)
    if run["exit"] != 0 or run["crash"]:
        return f"Command failed with exit code {run['exit']}"
    return None


@pytest.fixture
def hgp_verdict_failure(hgp_run: dict, hgp_verdict: str) -> str | None:
    """Suite-level verdicts for what no single case shows; a timeout or job failure is a pytest error."""
    if not hgp_run["ran"] and not hgp_run["job_error"]:
        pytest.skip("not run: suite setup failed")
    return _overall_status(hgp_run) if hgp_verdict == "overall_status" else _suite_verdict(hgp_run)

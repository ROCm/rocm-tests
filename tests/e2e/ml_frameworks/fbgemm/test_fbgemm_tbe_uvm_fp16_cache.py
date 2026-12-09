# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_fbgemm_tbe_uvm_fp16_cache.py — FBGEMM split table-batched embedding (TBE)

Upstream ref: https://github.com/pytorch/FBGEMM.git @ v1.8.0
OSS license: Apache-2.0

Validates:
    1. FBGEMM does not force FP32 cache on ROCm (fix presence check).
    2. Half4::store uses one 64-bit store (not split stores) in float.cuh.
    3. UVM backward performance ratio (FP16/FP32) ≤ 1.5x (fix validation check).
    4. UVM forward performance ratio (FP16/FP32) ≤ 1.2x (no regression).
    5. Device-memory backward ratio ≤ 1.5x (regression guard on non-UVM path).
    6. FBGEMM cache correctness tests pass or skip only on ROCm-excluded tests.
"""

from dataclasses import dataclass
import logging
import os
import re
import shlex
import statistics

import pytest

from tests.e2e.ml_frameworks.fbgemm._constants import (
    BENCH_ITERS,
    BENCH_REPS,
    BENCH_WARMUP,
    CONTAINER_MOUNT_FLAGS,
    DEV_BWD_MAX_RATIO,
    EARLY_STOP_RATIO,
    RUN_TIMEOUT,
    UVM_BWD_MAX_RATIO,
    UVM_FWD_MAX_RATIO,
)

logger = logging.getLogger(__name__)

# Regex patterns extracted from the original tbe_uvm_ab.py test.
_OVERRIDE_LOG = "Override cache_precision=SparseType.FP32 on ROCm"
_DEBUG_LOG = re.compile(r"\[AMD FP16 TEST\] cache_precision=<?(?:SparseType\.)?(\w+)")
_FWD_RE = re.compile(r"(?<!UVM )(?<!GPU )(?<!Mixed )Forward, B: .*T: *([\d.]+)us")
_BWD_RE = re.compile(r"Backward, B: .*BW: *([\d.]+) GB/s, T: *([\d.]+)us")
_MANAGED_RE = re.compile(r"Managed option: (\S+)")
_ERROR_RE = re.compile(r"hipError|HIP error|Memory access fault|Segmentation fault|Traceback")

# ROCm Half4::store fix detection regexes (from tbe_uvm_ab.py).
_HALF4_ROCM_RE = re.compile(r"struct Half4\b.*?store\(at::Half\* p\)\s*\{\s*#ifdef USE_ROCM(.*?)#el", re.S)
_OLD_STORE_RE = re.compile(r"\bp\[\d\]\s*=|reinterpret_cast<unsigned int\s*\*>\(p\b")
_NEW_STORE_RE = re.compile(r"reinterpret_cast<(?:uint2|uint64_t|unsigned long long|int2|long long)\s*\*>\(p\)")


@dataclass
class _BenchmarkResult:
    """Parsed benchmark result from one TBE run."""

    managed: str  # "managed" or "device"
    cache: str  # "fp16" or "fp32"
    rc: int  # exit code
    fwd_us: float | None  # forward time (microseconds)
    bwd_us: float | None  # backward time (microseconds)
    bwd_bw: float | None  # backward bandwidth (GB/s)
    debug_prec: str | None  # logged cache precision
    override_seen: bool  # True if forced FP32 override log line found
    crash: bool  # True if benchmark crashed
    invalid: str | None  # None if valid, error message otherwise


@dataclass
class _CacheTestResult:
    """Parsed cache correctness test result counts."""

    passed: int
    failed: int
    skipped: int
    rocm_skipped: int
    error: int
    rc: int


def _extract_benchmark_times(
    output: str,
) -> tuple[float | None, float | None, float | None]:
    """Extract forward time, backward time, and bandwidth from benchmark output."""
    fwd = _FWD_RE.findall(output)
    bwd = _BWD_RE.findall(output)
    fwd_us: float | None = float(fwd[-1]) if fwd else None
    bwd_bw: float | None = None
    bwd_us: float | None = None
    if bwd:
        bwd_bw, bwd_us = float(bwd[-1][0]), float(bwd[-1][1])
    return fwd_us, bwd_us, bwd_bw


def _parse_cache_test_summary(output: str) -> _CacheTestResult:
    """Parse pytest summary line from cache_test.py output."""
    summary = [line for line in output.splitlines() if re.match(r"=+ .* in [\d.]+s", line)]
    counts = {"passed": 0, "failed": 0, "skipped": 0, "error": 0}
    for n, kind in re.findall(r"(\d+) (passed|failed|skipped|errors?)", summary[-1] if summary else ""):
        counts[kind.rstrip("s") if kind.startswith("error") else kind] += int(n)
    rocm_skipped = sum(int(n) for n in re.findall(r"^SKIPPED \[(\d+)\] .*doesn't work on the ROCm stack", output, re.M))
    # Pytest returns 1 for test failures and 5 when no tests are collected.
    rc = 0  # Will be set by caller from actual subprocess exit code.
    return _CacheTestResult(
        passed=counts["passed"],
        failed=counts["failed"],
        skipped=counts["skipped"],
        rocm_skipped=rocm_skipped,
        error=counts["error"],
        rc=rc,
    )


def _run_benchmark(
    target_executor,
    fbgemm_container_path: str,
    managed: str,
    cache_prec: str,
    iters: int,
    warmup: int,
) -> _BenchmarkResult:
    """Run one TBE benchmark variant (managed/device, fp16/fp32 cache)."""
    benchmark_py = f"{fbgemm_container_path}/fbgemm_gpu/bench/split_table_batched_embeddings_benchmark.py"
    cmd = (
        f"python3 {shlex.quote(benchmark_py)} device "
        f"--managed {managed} "
        f"--weights-precision fp16 "
        f"--cache-precision {cache_prec} "
        f"--output-dtype bf16 "
        f"--iters {iters} "
        f"--warmup-runs {warmup}"
    )

    try:
        result = target_executor.run(cmd, timeout=RUN_TIMEOUT)
        output = result.stdout + result.stderr
        rc = result.exit_code
    except Exception as e:
        logger.error("Benchmark %s/%s failed: %s", managed, cache_prec, e)
        output = str(e)
        rc = 2

    fwd_us, bwd_us, bwd_bw = _extract_benchmark_times(output)
    dbg = _DEBUG_LOG.findall(output)
    debug_prec = dbg[-1] if dbg else None
    override_seen = _OVERRIDE_LOG in output
    managed_seen = _MANAGED_RE.search(output)
    managed_seen_val = managed_seen.group(1) if managed_seen else None
    crash = rc != 0 or bool(_ERROR_RE.search(output))

    # pylint: disable=line-too-long

    # Validation: check for inconsistencies.
    invalid = None
    if crash:
        tail = "\n".join(output.strip().splitlines()[-15:])
        invalid = f"benchmark crashed (exit {rc}); tail:\n{tail}"
    elif managed_seen_val != managed:
        invalid = f"Managed option is {managed_seen_val}, expected {managed}"
    elif override_seen:
        invalid = "log shows the forced FP32 override"
    elif debug_prec and cache_prec not in debug_prec.lower():
        invalid = f"log reports cache_precision={debug_prec}, expected {cache_prec}"
    elif not crash and (fwd_us is None or bwd_us is None):
        invalid = "no Forward/Backward timing line in the log"

    logger.info(
        "Benchmark %s cache=%s: fwd=%.1f us bwd=%.1f us (%.1f GB/s) debug=%s exit=%d",
        managed,
        cache_prec,
        fwd_us or 0,
        bwd_us or 0,
        bwd_bw or 0,
        debug_prec,
        rc,
    )
    # pylint: enable=line-too-long

    return _BenchmarkResult(
        managed=managed,
        cache=cache_prec,
        rc=rc,
        fwd_us=fwd_us,
        bwd_us=bwd_us,
        bwd_bw=bwd_bw,
        debug_prec=debug_prec,
        override_seen=override_seen,
        crash=crash,
        invalid=invalid,
    )


def _run_cache_tests(target_executor, fbgemm_container_path: str) -> _CacheTestResult:
    """Run the FBGEMM FP32/FP16 cache correctness tests via pytest."""
    test_dir = f"{fbgemm_container_path}/fbgemm_gpu/test"
    cmd = (
        f"cd {shlex.quote(test_dir)} && "
        "python3 -m pytest -v -rsx ./tbe/cache/cache_test.py "
        "-k 'test_cache_pipeline or test_cache_prefetch_pipeline' "
        "-e FBGEMM_TEST_WITH_ROCM=1"
    )

    try:
        result = target_executor.run(cmd, timeout=RUN_TIMEOUT)
        output = result.stdout + result.stderr
        rc = result.exit_code
    except Exception as e:
        logger.error("Cache correctness tests failed: %s", e)
        output = str(e)
        rc = 2

    summary = _parse_cache_test_summary(output)
    summary.rc = rc
    return summary


def _half4_store_check(fbgemm_repo_path: str) -> tuple[bool | None, str]:
    """Check if Half4::store uses 64-bit store (not split stores).

    Reads float.cuh from the FBGEMM checkout and checks for the fixed pattern.
    Returns (is_fixed, state_description).
    """
    float_cuh = os.path.join(fbgemm_repo_path, "fbgemm_gpu/include/fbgemm_gpu/utils/float.cuh")
    try:
        with open(float_cuh, encoding="utf-8") as f:
            text = f.read()
    except OSError as e:
        logger.warning("Cannot read float.cuh: %s", e)
        return None, "unknown (float.cuh not readable)"

    m = _HALF4_ROCM_RE.search(text)
    if not m:
        return None, "not recognized"

    if _OLD_STORE_RE.search(m.group(1)):
        return False, "absent (split stores)"
    if _NEW_STORE_RE.search(m.group(1)):
        return True, "present"
    return None, "not recognized"


def _ensure_click(target_executor) -> None:
    """Install the benchmark CLI dependency when it is absent from the container."""
    check = target_executor.run("python3 -c 'import click'")
    if check.ok:
        return

    logger.info("Python package 'click' is missing; installing it in the test container")
    install = target_executor.run(
        "python3 -m pip install --disable-pip-version-check click",
        timeout=120.0,
    )
    if not install.ok:
        detail = (install.stderr or install.stdout).strip()[-1000:]
        pytest.fail(
            "FBGEMM benchmark requires Python package 'click'; installation in the test container "
            f"failed (exit {install.exit_code}): {detail}"
        )


@pytest.mark.container(
    ipc="host",
    extra_run_flags=f"-e HSA_XNACK=1 -e HIP_VISIBLE_DEVICES=0 {CONTAINER_MOUNT_FLAGS}",
)
@pytest.mark.runtime.soak  # type: ignore[attr-defined]
def test_fbgemm_tbe_uvm_fp16_cache(target_executor, fbgemm_repo, fbgemm_container_path: str):  # noqa: C901
    """Validate FBGEMM TBE UVM FP16 cache performance and correctness.

    Runs the full A/B benchmark pipeline in a PyTorch container:
      1. Fix check: verifies no forced FP32 cache override and 64-bit store present.
      2. UVM benchmark: compares FP16 vs FP32 cache precision over N reps.
      3. Device control: same benchmark with device-memory (regression guard).
      4. Cache correctness: runs FBGEMM's cache_test.py pipeline tests.
      5. Performance validation: asserts ratio limits (backward ≤1.5, forward ≤1.2).
      6. Early-stop: skips remaining reps if 1st rep ratio > 10x.

    Args:
        target_executor: Framework's container executor.
        fbgemm_repo: Session-scoped FBGEMM checkout path (controller-local).
        fbgemm_container_path: Container-relative path to FBGEMM (/workspace/external/fbgemm).

    Raises:
        AssertionError: On fix missing, performance regression, or test failure.
    """
    repo_path = str(fbgemm_repo)
    failures = []
    invalids = []

    logger.info("FBGEMM TBE UVM FP16 cache test starting")
    _ensure_click(target_executor)

    # --- Fix check: FP32 override and Half4::store ---
    logger.info("Checking FP16 cache fix...")
    store_fixed, store_state = _half4_store_check(repo_path)
    if store_fixed is False:
        failures.append("fix missing: Half4::store does not use 64-bit store")
    elif store_fixed is None:
        invalids.append(f"fix check: float.cuh not recognized ({store_state})")

    logger.info("Half4::store state: %s", store_state)

    # --- Query GPU arch ---
    gpu_info_script = (
        "import torch; "
        'print("GPU:", torch.cuda.get_device_name(0)); '
        'print("ARCH:", torch.cuda.get_device_properties(0).gcnArchName)'
    )
    env_check = target_executor.run(f"python3 -c {shlex.quote(gpu_info_script)}")
    gpu_arch = ""
    if env_check.ok:
        for line in env_check.stdout.splitlines():
            if "ARCH:" in line:
                gpu_arch = line.split()[-1]
        logger.info("GPU arch detected: %s", gpu_arch)
    else:
        invalids.append(f"cannot query GPU arch: {env_check.stderr[:200]}")

    # --- UVM and Device benchmarks ---
    uvm_results = []
    dev_results = []

    logger.info(
        "Running UVM A/B benchmark (%d reps, %d iters, %d warmup)",
        BENCH_REPS,
        BENCH_ITERS,
        BENCH_WARMUP,
    )
    for rep in range(1, BENCH_REPS + 1):
        logger.info("UVM A/B rep %d/%d", rep, BENCH_REPS)
        for cache_mode in ("fp32", "fp16"):
            br = _run_benchmark(
                target_executor,
                fbgemm_container_path,
                "managed",
                cache_mode,
                BENCH_ITERS,
                BENCH_WARMUP,
            )
            uvm_results.append(br)
            if br.invalid:
                invalids.append(f"uvm_{cache_mode}_{rep}: {br.invalid}")
            elif br.crash:
                failures.append(f"uvm_{cache_mode}_{rep} crashed")

        # Early-stop: if FP16/FP32 ratio in backward time > EARLY_STOP_RATIO after
        # rep 1.
        if rep == 1 and len(uvm_results) >= 2:
            fp16_bwd = uvm_results[-1].bwd_us
            fp32_bwd = uvm_results[-2].bwd_us
            if fp16_bwd and fp32_bwd and fp16_bwd / fp32_bwd > EARLY_STOP_RATIO:
                logger.warning(
                    "Early-stop after rep 1: backward ratio %.1f > %.1f",
                    fp16_bwd / fp32_bwd,
                    EARLY_STOP_RATIO,
                )
                break

    logger.info("Running device-memory control benchmark")
    for cache_mode in ("fp32", "fp16"):
        br = _run_benchmark(
            target_executor,
            fbgemm_container_path,
            "device",
            cache_mode,
            BENCH_ITERS,
            BENCH_WARMUP,
        )
        dev_results.append(br)
        if br.invalid:
            invalids.append(f"dev_{cache_mode}: {br.invalid}")
        elif br.crash:
            failures.append(f"dev_{cache_mode} crashed")

    logger.info("Running FP16 cache correctness tests")
    cache_results = _run_cache_tests(target_executor, fbgemm_container_path)

    # --- Performance ratio assertions ---
    def _median(runs: list[_BenchmarkResult], key: str) -> float | None:
        """Get median of a metric across valid runs."""
        vals = [getattr(r, key) for r in runs if getattr(r, key) is not None]
        return statistics.median(vals) if vals else None

    if uvm_results:
        fp16_runs = [r for r in uvm_results if r.cache == "fp16"]
        fp32_runs = [r for r in uvm_results if r.cache == "fp32"]
        uvm_fp16_bwd = _median(fp16_runs, "bwd_us")
        uvm_fp32_bwd = _median(fp32_runs, "bwd_us")
        uvm_fp16_fwd = _median(fp16_runs, "fwd_us")
        uvm_fp32_fwd = _median(fp32_runs, "fwd_us")

        if uvm_fp16_bwd and uvm_fp32_bwd:
            uvm_bwd_ratio = uvm_fp16_bwd / uvm_fp32_bwd
            logger.info("UVM backward ratio: %.2f (max %.2f)", uvm_bwd_ratio, UVM_BWD_MAX_RATIO)
            if uvm_bwd_ratio > UVM_BWD_MAX_RATIO:
                failures.append(
                    f"UVM backward ratio {uvm_bwd_ratio:.2f} > {UVM_BWD_MAX_RATIO} (performance regression)"
                )

        if uvm_fp16_fwd and uvm_fp32_fwd:
            uvm_fwd_ratio = uvm_fp16_fwd / uvm_fp32_fwd
            logger.info("UVM forward ratio: %.2f (max %.2f)", uvm_fwd_ratio, UVM_FWD_MAX_RATIO)
            if uvm_fwd_ratio > UVM_FWD_MAX_RATIO:
                failures.append(f"UVM forward ratio {uvm_fwd_ratio:.2f} > {UVM_FWD_MAX_RATIO}")

    if dev_results:
        dev_fp16_runs = [r for r in dev_results if r.cache == "fp16"]
        dev_fp32_runs = [r for r in dev_results if r.cache == "fp32"]
        dev_fp16_bwd = _median(dev_fp16_runs, "bwd_us")
        dev_fp32_bwd = _median(dev_fp32_runs, "bwd_us")
        if dev_fp16_bwd and dev_fp32_bwd:
            dev_bwd_ratio = dev_fp16_bwd / dev_fp32_bwd
            logger.info(
                "Device backward ratio: %.2f (max %.2f)",
                dev_bwd_ratio,
                DEV_BWD_MAX_RATIO,
            )
            if dev_bwd_ratio > DEV_BWD_MAX_RATIO:
                failures.append(f"device-memory control ratio {dev_bwd_ratio:.2f} > {DEV_BWD_MAX_RATIO} (regression)")

    # --- Cache test result validation ---
    if cache_results:
        logger.info(
            "Cache tests: passed=%d failed=%d skipped=%d (rocm_skipped=%d)",
            cache_results.passed,
            cache_results.failed,
            cache_results.skipped,
            cache_results.rocm_skipped,
        )
        if cache_results.failed:
            failures.append(f"FP16 cache correctness: {cache_results.failed} test(s) failed")
        elif cache_results.error or cache_results.rc not in (0, 1, 5):
            invalids.append(f"cache tests did not run cleanly (exit {cache_results.rc})")
        other_skips = cache_results.skipped - cache_results.rocm_skipped
        if other_skips > 0:
            invalids.append(f"{other_skips} cache test(s) skipped for non-ROCm reasons")

    # --- GPU arch notes ---
    if gpu_arch:
        arch_base = gpu_arch.split(":")[0] if ":" in gpu_arch else gpu_arch
        if arch_base == "gfx950":
            logger.info("NOTE: gfx950 slowdown detection unavailable; timing gate requires gfx90a or gfx942")
        elif arch_base not in ("gfx90a", "gfx942"):
            logger.warning(
                "NOTE: timing gate validated on gfx90a/gfx942 only, not %s",
                arch_base,
            )

    # --- Print summary and fail if needed ---
    sep = "=" * 70
    print(f"\n{sep}")
    print("FBGEMM TBE UVM FP16 cache test summary")
    print(sep)
    if failures:
        for msg in failures:
            print(f"FAIL: {msg}")
        print("Overall: FAIL")
    elif invalids:
        for msg in invalids:
            print(f"INVALID: {msg}")
        print("Overall: INVALID")
    else:
        print("Overall: PASS")
    print(f"{sep}\n")

    # Assert on failures or invalids
    assert not failures, f"Test failures: {'; '.join(failures)}"
    assert not invalids, f"Test invalids: {'; '.join(invalids)}"

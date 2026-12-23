# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Helpers for the rocblas-bench int32-overflow tests.

``judge`` reads one captured ``rocblas-bench`` run and returns a verdict: a plain pass (a plausible row, or a
rejection with the expected diagnostic), or a problem (an impossible or wrapped row, a missing hint, a crash,
an unexpected allocation). ``fits`` sizes a case against device and host memory so a case that cannot fit is
skipped instead of failing.

The reported defect: ``rocblas-bench -f dot -r h -n 34359738368`` printed a row. ``n`` was truncated to int32
for the kernel launch but not for the metrics, so the row showed throughput no GPU can reach. The fix makes
the default API reject any ``n``/``m``/``k`` that does not fit int32 and hint at ``--api 1`` (ILP64).

Nothing here talks to a GPU; it only reads text.
"""

from __future__ import annotations

import logging
import math
import os
import re
from dataclasses import dataclass, field
from typing import Optional

import pytest

logger = logging.getLogger(__name__)

INT32_MAX = 2147483647
INT32_MIN = -2147483648

# Ceilings, GB/s. Keyed by the bare gfx name; anything else uses the default, which is far below the
# customer's 5.8e7 GB/s row yet far above any real card.
_HBM_PEAK_GBS = {"gfx942": 6000.0}
_DEFAULT_HBM_PEAK_GBS = 8000.0
_DEFAULT_PEAK_GFLOPS = 2300000.0

_BYTES_PER_ELEM = {"h": 2, "s": 4, "d": 8, "c": 8, "z": 16}

# Every routine's CSV header holds this column, so one parser covers dot, axpy, gemv and gemm.
_HEADER_MARKER = "rocblas-Gflops"
_OVERFLOW_RE = re.compile(r"argument int32 overflow:\s*([A-Za-z_][A-Za-z0-9_]*)")
_API_HINT_RE = re.compile(r"--api\s*1\b")
_VRAM_LINE_RE = re.compile(r"with\s+([0-9]+(?:\.[0-9]+)?)\s*GB memory")

# Substrings that mean the allocation did not fit.
_SKIP_MARKERS = ("skip: VRAM", "hip OutOfMemory", "Warning: hip can't allocate", "Memory allocation failure")
# Substrings that mean the process went wrong, as opposed to the bench reporting a result.
_CRASH_MARKERS = (
    "Memory access fault",
    "Segmentation fault",
    "core dumped",
    "dumped core",
    "Aborted",
    "HSA_STATUS_ERROR",
    "GPU Hang",
    "HW Exception",
)

VERDICTS_FAIL = frozenset(
    {
        "IMPOSSIBLE_ROW",
        "WRAPPED_ROW",
        "SILENT_REJECTION",
        "MISSING_API_HINT",
        "WRONG_DIAGNOSTIC_ARG",
        "UNEXPECTED_ACCEPT",
        "UNEXPECTED_REJECT",
        "UNEXPECTED_ALLOCATION",
        "CRASH",
        "TIMEOUT",
    }
)
VERDICTS_SKIP = frozenset({"SKIPPED_VRAM"})


@dataclass
class Parsed:
    """What was found in one captured rocblas-bench run."""

    row: Optional[dict[str, str]] = None
    overflow_arg: Optional[str] = None
    api_hint: bool = False
    skip_marker: Optional[str] = None
    crash_marker: Optional[str] = None

    def echo(self, key: str) -> Optional[str]:
        if self.row is None:
            return None
        for k, v in self.row.items():
            if k.strip().lower() == key.lower():
                return v.strip()
        return None

    def numeric(self, key: str) -> Optional[float]:
        v = self.echo(key)
        if v is None or v == "":
            return None
        try:
            return float(v)
        except ValueError:
            return None


def parse_output(text: str) -> Parsed:
    out = Parsed()
    for marker in _CRASH_MARKERS:
        if marker in text:
            out.crash_marker = marker
            break
    for marker in _SKIP_MARKERS:
        if marker in text:
            out.skip_marker = marker
            break
    match = _OVERFLOW_RE.search(text)
    if match:
        out.overflow_arg = match.group(1)
    out.api_hint = bool(_API_HINT_RE.search(text))

    lines = text.splitlines()
    for i, line in enumerate(lines):
        if _HEADER_MARKER in line and "," in line:
            header_cols = [c.strip() for c in line.split(",")]
            # The data row is the next line with the same column count. One row is printed per run.
            for candidate in lines[i + 1 :]:
                candidate = candidate.strip()
                if not candidate:
                    continue
                row_cols = [c.strip() for c in candidate.split(",")]
                if len(row_cols) != len(header_cols):
                    continue
                out.row = dict(zip(header_cols, row_cols))
                break
            break
    return out


def parse_vram_gib(text: str) -> Optional[float]:
    """Return the device memory in GiB from the startup banner, or ``None``."""
    match = _VRAM_LINE_RE.search(text)
    if not match:
        return None
    # The banner's "GB" is decimal (1e9 bytes); convert to GiB.
    return float(match.group(1)) * 1e9 / (1024**3)


def element_counts(routine: str, n: Optional[int], m: Optional[int], k: Optional[int]) -> tuple[int, int]:
    """Return ``(elements_moved, flops)`` for the routine's working set."""
    if routine == "dot":
        assert n is not None
        return 2 * n, 2 * n
    if routine == "axpy":
        assert n is not None
        return 3 * n, 2 * n
    if routine == "gemv":
        assert m is not None and n is not None
        return (m * n + m + n), 2 * m * n
    if routine == "gemm":
        assert m is not None and n is not None and k is not None
        return (m * k + k * n + m * n), 2 * m * n * k
    raise ValueError(f"unknown routine: {routine}")


def _throughput_ceiling_gbs(hbm_peak_gbs: float, working_set_bytes: int) -> float:
    if working_set_bytes >= 1024**3:
        return hbm_peak_gbs * 1.2
    # A set under 1 GiB can be served from cache, so a tight HBM ceiling would fail a healthy small row.
    return hbm_peak_gbs * 20.0


def _gflops_ceiling(peak_gflops: float, gbs_ceiling: float, working_set_bytes: int, flops: int) -> float:
    # Every shape here is memory-bound: flops per byte times the bandwidth ceiling bounds the rate.
    if working_set_bytes <= 0:
        return peak_gflops * 1.2
    return (flops / float(working_set_bytes)) * gbs_ceiling


def _bad_metric(value: Optional[float], echoed: Optional[str], require_positive: bool = False) -> bool:
    """True when a metric column is present but missing, non-finite or out of range.

    A column the routine's CSV simply lacks (gemm has no GB/s column) is not a defect.
    """
    if echoed is None:
        return False
    if value is None or not math.isfinite(value):
        return True
    return value <= 0 if require_positive else value < 0


def _fits_int32(api: int, *values: Optional[int]) -> bool:
    if api != 0:
        return True
    return all(v is None or INT32_MIN <= v <= INT32_MAX for v in values)


@dataclass
class Verdict:
    verdict: str
    detail: str
    gbps: str = "-"
    gflops: str = "-"
    us: str = "-"
    arg: str = "-"
    api_hint: bool = False
    parsed: Parsed = field(default_factory=Parsed)

    @property
    def failed(self) -> bool:
        return self.verdict in VERDICTS_FAIL

    @property
    def skipped(self) -> bool:
        return self.verdict in VERDICTS_SKIP

    def __str__(self) -> str:
        return f"{self.verdict}: {self.detail}"


def judge(
    text: str,
    routine: str,
    precision: str,
    expect: str,
    *,
    n: Optional[int] = None,
    m: Optional[int] = None,
    k: Optional[int] = None,
    api: int = 0,
    expect_arg: Optional[str] = None,
    hbm_peak_gbs: float = _DEFAULT_HBM_PEAK_GBS,
    peak_gflops: float = _DEFAULT_PEAK_GFLOPS,
    consistency_tol: float = 0.05,
) -> Verdict:
    """Judge one captured run. ``expect`` is ``accept``, ``reject`` or ``accept_or_reject``."""
    parsed = parse_output(text)

    def done(verdict: str, detail: str) -> Verdict:
        return Verdict(
            verdict,
            detail,
            gbps=parsed.echo("rocblas-GB/s") or "-",
            gflops=parsed.echo("rocblas-Gflops") or "-",
            us=parsed.echo("us") or "-",
            arg=parsed.overflow_arg or "-",
            api_hint=parsed.api_hint,
            parsed=parsed,
        )

    # 1. A crash beats everything.
    if parsed.crash_marker:
        return done("CRASH", f"crash marker found: {parsed.crash_marker}")

    # 2. A memory skip is not a row. When the case must be rejected, reaching the allocator means the argument
    #    check did not fire first, which is the regression this suite exists to catch.
    if parsed.skip_marker:
        if expect == "reject":
            return done(
                "UNEXPECTED_ALLOCATION",
                f"argument check did not reject before allocating; allocation then failed: {parsed.skip_marker}",
            )
        return done("SKIPPED_VRAM", f"allocation did not fit: {parsed.skip_marker}")

    value_fits = _fits_int32(api, n, m, k)

    # 3. A metric row was printed.
    if parsed.row is not None:
        mismatches = []
        for key, requested in (("N", n), ("M", m), ("K", k)):
            if requested is None:
                continue
            got = parsed.numeric(key)
            if got is None or int(got) != requested:
                mismatches.append(f"{key} requested={requested} echoed={parsed.echo(key)}")
        if mismatches:
            return done("WRAPPED_ROW", "; ".join(mismatches))

        elements, flops = element_counts(routine, n, m, k)
        working_set_bytes = elements * _BYTES_PER_ELEM[precision]
        gbs_val = parsed.numeric("rocblas-GB/s")
        gflops_val = parsed.numeric("rocblas-Gflops")
        us_val = parsed.numeric("us")
        gbs_ceiling = _throughput_ceiling_gbs(hbm_peak_gbs, working_set_bytes)
        gf_ceiling = _gflops_ceiling(peak_gflops, gbs_ceiling, working_set_bytes, flops)

        problems = []
        if _bad_metric(gflops_val, parsed.echo("rocblas-Gflops")):
            problems.append(f"rocblas-Gflops is not a finite, non-negative number: {parsed.echo('rocblas-Gflops')!r}")
        if _bad_metric(gbs_val, parsed.echo("rocblas-GB/s")):
            problems.append(f"rocblas-GB/s is not a finite, non-negative number: {parsed.echo('rocblas-GB/s')!r}")
        if _bad_metric(us_val, parsed.echo("us"), require_positive=True):
            problems.append(f"us is not a finite, positive number: {parsed.echo('us')!r}")
        if gbs_val is not None and gbs_val > gbs_ceiling:
            problems.append(f"GB/s {gbs_val:.4f} exceeds ceiling {gbs_ceiling:.4f} (hbm_peak_gbs={hbm_peak_gbs:.1f})")
        if gflops_val is not None and gflops_val > gf_ceiling:
            problems.append(f"Gflops {gflops_val:.4f} exceeds ceiling {gf_ceiling:.4f}")
        big_enough = working_set_bytes >= 64 * 1024**2
        if gbs_val is not None and gbs_val > 0 and us_val is not None and us_val > 0 and big_enough:
            recomputed = working_set_bytes / (us_val * 1e-6) / 1e9
            rel_diff = abs(recomputed - gbs_val) / gbs_val
            if rel_diff > consistency_tol:
                problems.append(
                    f"GB/s {gbs_val:.4f} inconsistent with us={us_val:.4f} "
                    f"(recomputed {recomputed:.4f}, {rel_diff * 100.0:.1f}% off, tol {consistency_tol * 100.0:.1f}%)"
                )
        if problems:
            return done("IMPOSSIBLE_ROW", "; ".join(problems))
        if expect == "reject":
            return done("UNEXPECTED_ACCEPT", "a row was printed for a case that must be rejected")
        return done("VALID_ROW", "row is plausible and matches the request")

    # 4. No row was printed.
    if value_fits:
        # In range for this API, so an overflow diagnostic is wrong whatever the case expected.
        if parsed.overflow_arg:
            return done(
                "UNEXPECTED_REJECT", f"overflow diagnostic fired for {parsed.overflow_arg}, which fits int32"
            )
        if expect == "accept":
            return done("UNEXPECTED_REJECT", "no row and no overflow diagnostic for a case that must be accepted")
        return done("REJECTED_AT_BOUNDARY", "rejected without the overflow diagnostic; value fits int32")

    if parsed.overflow_arg:
        if expect_arg and parsed.overflow_arg != expect_arg:
            return done("WRONG_DIAGNOSTIC_ARG", f"diagnostic named '{parsed.overflow_arg}', expected '{expect_arg}'")
        if not parsed.api_hint:
            return done("MISSING_API_HINT", f"diagnostic named '{parsed.overflow_arg}' but no --api 1 hint")
        if expect == "accept":
            return done("UNEXPECTED_REJECT", "overflow diagnostic fired for a case that must be accepted (--api 1)")
        return done("REJECTED_AS_EXPECTED", f"diagnostic named '{parsed.overflow_arg}' with the --api 1 hint")

    # No diagnostic at all.
    if expect == "accept":
        return done("UNEXPECTED_REJECT", "no row and no diagnostic for a case that must be accepted")
    return done("SILENT_REJECTION", "no row and no overflow diagnostic")


def host_available_gib(executor) -> float:
    """Available host memory in GiB, read on the machine that runs the bench."""
    if os.name == "nt":
        import ctypes  # pylint: disable=import-outside-toplevel

        class _MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatus()
        status.dwLength = ctypes.sizeof(_MemoryStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))  # type: ignore[attr-defined]
        return status.ullAvailPhys / 1024**3
    result = executor.run("awk '/MemAvailable:/ { print $2 }' /proc/meminfo", timeout=30.0)
    text = (result.stdout or "").strip().splitlines()
    return float(text[-1]) / 1024 / 1024 if result.ok and text else 0.0


class RocblasBench:
    """Runs ``rocblas-bench`` on the target and judges the output."""

    def __init__(self, target_executor, binary_cmd, binary: str, gpu_arch: Optional[str]) -> None:
        self._executor = target_executor
        self._binary_cmd = binary_cmd
        self._binary = binary
        arch = (gpu_arch or "").split(":")[0]
        self.hbm_peak_gbs = _HBM_PEAK_GBS.get(arch, _DEFAULT_HBM_PEAK_GBS)
        self.peak_gflops = _DEFAULT_PEAK_GFLOPS
        self.require_big_mem = os.environ.get("ROCM_TEST_REQUIRE_BIG_MEM", "0") == "1"
        self._device_gib: Optional[float] = None

    def run(self, args: str, timeout: float = 900.0) -> str:
        """Run one bench command and return its stdout and stderr together."""
        logger.info("rocblas-bench %s", args)
        result = self._executor.run(self._binary_cmd(self._binary, args), timeout=timeout)
        return (result.stdout or "") + (result.stderr or "")

    @property
    def device_gib(self) -> float:
        """Device memory in GiB, read from the bench startup banner."""
        if self._device_gib is None:
            gib = parse_vram_gib(self.run("-f dot -r s -n 1000 -i 1 -j 0", timeout=300.0))
            if gib is None:
                pytest.fail("could not read the device memory from the rocblas-bench startup banner")
            self._device_gib = gib
        return self._device_gib

    def require_fit(
        self,
        routine: str,
        precision: str,
        *,
        n: Optional[int] = None,
        m: Optional[int] = None,
        k: Optional[int] = None,
        overhead_gib: float = 2.0,
    ) -> None:
        """Skip (or fail, with ``ROCM_TEST_REQUIRE_BIG_MEM=1``) when the case does not fit device or host memory."""
        elements, _ = element_counts(routine, n, m, k)
        device_bytes = elements * _BYTES_PER_ELEM[precision]
        gib = 1024**3
        device_budget = self.device_gib * 0.85 * gib
        host_budget = host_available_gib(self._executor) * 0.80 * gib
        reasons = []
        if device_bytes > device_budget:
            reasons.append(f"device needs {device_bytes / gib:.2f} GiB, budget is {device_budget / gib:.2f} GiB")
        if device_bytes + overhead_gib * gib > host_budget:
            reasons.append(
                f"host needs {(device_bytes + overhead_gib * gib) / gib:.2f} GiB, budget is {host_budget / gib:.2f} GiB"
            )
        if not reasons:
            return
        reason = "does not fit: " + "; ".join(reasons)
        if self.require_big_mem:
            pytest.fail(reason)
        pytest.skip(reason)

    def judge(self, text: str, routine: str, precision: str, expect: str, **kwargs) -> Verdict:
        return judge(
            text, routine, precision, expect, hbm_peak_gbs=self.hbm_peak_gbs, peak_gflops=self.peak_gflops, **kwargs
        )

    def assert_ok(self, verdict: Verdict, *, extra: str = "") -> None:
        """Fail on a problem verdict, skip on a memory skip, pass otherwise."""
        logger.info(
            "verdict=%s gbps=%s gflops=%s us=%s arg=%s",
            verdict.verdict,
            verdict.gbps,
            verdict.gflops,
            verdict.us,
            verdict.arg,
        )
        if verdict.failed:
            pytest.fail(f"{verdict}{extra}")
        if verdict.skipped:
            if self.require_big_mem:
                pytest.fail(str(verdict))
            pytest.skip(str(verdict))

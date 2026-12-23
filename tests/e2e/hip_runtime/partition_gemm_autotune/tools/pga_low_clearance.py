# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""One GEMM that fits a low-clearance slice, and one that does not; TunableOp stays off.

The oversize GEMM must fail for memory or an unsupported algorithm, and a small GEMM must still run.
"""

from __future__ import annotations

from collections import Counter
import math
import os
from pathlib import Path
import re

import pga_core as core

HEALTH_SIDE = 64
WORKER_TIMEOUT = 900

# A line has to name the fault. A bare "kfd" or "amdgpu" mention is not a failure.
FAULT_RE = re.compile(
    r"("
    r"\bpage[\s_-]?fault\b|"
    r"\bgpu fault\b|"
    r"\bfault detected\b|"
    r"\bgpu reset\b|"
    r"\bqueue timeout\b|"
    r"\bring\b.{0,80}\btimeout\b|"
    r"amdgpu_job_timedout|"
    r"\b(?:kfd|amdgpu)\b.{0,160}\b(?:fault|timeout|timedout|reset|hang)\b|"
    r"\b(?:fault|timeout|timedout|reset|hang)\b.{0,160}\b(?:kfd|amdgpu)\b|"
    r"\bmes\b.{0,80}\bfailed\b"
    r")",
    re.IGNORECASE,
)


def choose_sides(mem_bytes: int) -> tuple[int, int, int]:
    """Return (run_side, oversize_side, max_fit_side); bf16 A, B and C cost 6 * side * side bytes.

    The fit side stays at or below 2048; the oversize side needs more than 1.25 times the slice.
    """
    if mem_bytes <= 0:
        raise ValueError("measured HBM must be positive")
    fit = max(256, (int(math.sqrt(mem_bytes * 0.25 / 6.0)) // 256) * 256)
    run = min(fit, 2048)
    while run >= 256 and 6 * run * run >= mem_bytes:
        run -= 256
    if run < 256:
        raise ValueError("slice cannot hold a 256 GEMM")
    over = int(math.sqrt(mem_bytes * 1.25 / 6.0)) + 256
    over = ((over + 255) // 256) * 256
    if 6 * over * over <= int(mem_bytes * 1.25):
        over += 256
    return run, over, fit


def bytes_for(side: int) -> int:
    return 6 * side * side


def new_dmesg_lines(before: str, after: str) -> list[str]:
    """Lines in ``after`` that were not in ``before``."""
    if after.startswith(before):
        return [line for line in after[len(before) :].splitlines() if line.strip()]
    seen = Counter(before.splitlines())
    added = []
    for line in after.splitlines():
        if seen[line]:
            seen[line] -= 1
        elif line.strip():
            added.append(line)
    return added


def dmesg_hits(lines: list[str]) -> list[str]:
    return [line for line in lines if FAULT_RE.search(line)]


def is_oom(exc: BaseException) -> bool:
    if exc.__class__.__name__ == "OutOfMemoryError":
        return True
    text = str(exc).lower()
    return any(
        needle in text
        for needle in ("out of memory", "hiperroroutofmemory", "hip_error_out_of_memory", "cuda error: out of memory")
    )


def is_unsupported_algo(exc: BaseException) -> bool:
    """True for a hipBLASLt shape that has no supported algorithm or workspace."""
    text = str(exc).lower()
    needles = (
        "hipblaslt_status_not_supported",
        "hipblas_status_not_supported",
        "cublas_status_not_supported",
        "no valid solution",
        "no solution found",
        "unsupported algorithm",
        "unsupported algo",
        "no supported algorithm",
    )
    if any(needle in text for needle in needles):
        return True
    return "workspace" in text and any(
        token in text for token in ("not support", "unsupported", "no solution", "no valid", "algorithm", "algo")
    )


def _health_gemm() -> bool:
    import torch  # pylint: disable=import-outside-toplevel

    try:
        torch.cuda.empty_cache()
        generator = torch.Generator(device="cuda")
        generator.manual_seed(core.SEED)
        left = torch.randn(HEALTH_SIDE, HEALTH_SIDE, device="cuda", dtype=torch.bfloat16, generator=generator)
        right = torch.randn(HEALTH_SIDE, HEALTH_SIDE, device="cuda", dtype=torch.bfloat16, generator=generator)
        result = torch.matmul(left, right)
        torch.cuda.synchronize()
        return bool(torch.isfinite(result.float()).all())
    except Exception:  # pylint: disable=broad-exception-caught
        return False


def _fit_worker(side: int, result: Path) -> int:
    import torch  # pylint: disable=import-outside-toplevel

    finite, close, error, max_abs = False, False, "", None
    try:
        # The CPU reference multiplies the same bf16 values; a float32 reference of the values
        # before the cast is a different GEMM and misses atol 2e-2 at K=2048.
        generator = torch.Generator(device="cuda")
        generator.manual_seed(core.SEED)
        left = torch.randn(side, side, device="cuda", dtype=torch.bfloat16, generator=generator)
        right = torch.randn(side, side, device="cuda", dtype=torch.bfloat16, generator=generator)
        reference = torch.matmul(left.float().cpu(), right.float().cpu())
        got = torch.matmul(left, right).float().cpu()
        finite = bool(torch.isfinite(got).all())
        max_abs = float((got - reference).abs().max().item())
        close = bool(torch.allclose(got, reference, rtol=core.RTOL, atol=core.ATOL))
    except Exception as exc:  # pylint: disable=broad-exception-caught
        error = f"{exc.__class__.__name__}: {exc}"
    ok = finite and close and not error
    payload = {"role": "fit", "side": side, "finite": finite, "close": close, "ok": ok, "error": error}
    if max_abs is not None:
        payload["max_abs_vs_fp32"] = max_abs
    print(f"fit finite={finite} close={close} max_abs_vs_fp32={max_abs}")
    core.write_json(result, payload)
    return core.PASS if ok else core.FAIL


def _oversize_worker(side: int, result: Path) -> int:
    import torch  # pylint: disable=import-outside-toplevel

    held: list = []
    oom, unsupported, succeeded, error = False, False, False, ""
    try:
        for _ in range(3):
            held.append(torch.empty(side, side, device="cuda", dtype=torch.bfloat16))
        torch.matmul(held[0], held[1], out=held[2])
        torch.cuda.synchronize()
        succeeded = True
    except Exception as exc:  # pylint: disable=broad-exception-caught
        if is_oom(exc):
            oom = True
        elif is_unsupported_algo(exc):
            unsupported = True
        else:
            error = f"{exc.__class__.__name__}: {exc}"
    finally:
        held.clear()
    healthy = _health_gemm()
    ok = (oom or unsupported) and healthy and not succeeded and not error
    reason = "oom" if oom else "unsupported_algo" if unsupported else ""
    core.write_json(
        result,
        {
            "role": "oversize",
            "side": side,
            "oom": oom,
            "unsupported_algo": unsupported,
            "reason": reason,
            "huge_succeeded": succeeded,
            "health_ok": healthy,
            "error": error,
            "ok": ok,
        },
    )
    print(f"oversize reason={reason or '-'} succeeded={succeeded} health_ok={healthy} error={error or '-'}")
    return core.PASS if ok else core.FAIL


def worker_main(args) -> int:
    if os.environ.get("PYTORCH_TUNABLEOP_FILENAME") or os.environ.get("PYTORCH_TUNABLEOP_ENABLED"):
        print("TunableOp must stay unset for this test")
        return core.PRECONDITION
    if args.role == "fit":
        return _fit_worker(args.side, Path(args.result))
    return _oversize_worker(args.side, Path(args.result))


def _run_worker(art: Path, hip: int, role: str, side: int) -> tuple[int, dict]:
    result = art / f"{role}.json"
    argv = core.worker_argv("lowc-worker", "--role", role, "--side", str(side), "--result", str(result))
    code = core.run_bounded(argv, core.child_env(hip, clear=core.TUNING_ENV), art, WORKER_TIMEOUT, art / f"{role}.log")
    return code, core.read_json(result) if result.is_file() else {}


def low_clearance_main(args) -> int:
    """Measure the lowest-clearance slice, run both GEMMs, and judge them with dmesg."""
    art = Path(args.art)
    art.mkdir(parents=True, exist_ok=True)
    rows = core.list_devices()
    if not rows:
        raise core.PreconditionError("no HIP device is visible")
    pick = sorted(rows, key=lambda row: (row["cu"] or 0, row["index"]))[0]
    mem_bytes, hip = int(pick["mem"]), int(pick["index"])
    run_side, over_side, max_fit = choose_sides(mem_bytes)
    print(f"slice HIP {hip} cu={pick['cu']} mem={mem_bytes}; fit side {run_side}, oversize side {over_side}")

    fit_rc, fit = _run_worker(art, hip, "fit", run_side)
    print(f"fit GEMM exit {fit_rc}")
    over_rc, over = _run_worker(art, hip, "oversize", over_side)
    print(f"oversize GEMM exit {over_rc}")
    after = art / "dmesg_after.txt"
    core.capture_dmesg(after)
    hits = dmesg_hits(
        new_dmesg_lines(
            Path(args.dmesg_before).read_text(encoding="utf-8", errors="replace"),
            after.read_text(encoding="utf-8", errors="replace"),
        )
    )

    failures = []
    if fit_rc != 0 or not fit.get("ok"):
        failures.append("fit GEMM did not match the CPU reference")
    if over_rc != 0 or not over.get("ok"):
        if over.get("huge_succeeded"):
            failures.append("oversize GEMM allocated and completed")
        elif not over.get("oom") and not over.get("unsupported_algo"):
            failures.append("oversize GEMM failed for a reason other than memory or an unsupported algorithm")
        elif not over.get("health_ok"):
            failures.append("device was not healthy after the oversize GEMM")
        else:
            failures.append("oversize GEMM did not pass")
    if bytes_for(run_side) >= mem_bytes:
        failures.append("fit shape does not fit the measured slice")
    if bytes_for(over_side) <= mem_bytes:
        failures.append("oversize shape fits in the measured slice")
    if hits:
        failures.append("dmesg recorded a GPU fault")

    max_abs = fit.get("max_abs_vs_fp32")
    lines = [
        f"verdict: {'PASS' if not failures else 'FAIL'}",
        f"slice_bytes: {mem_bytes}",
        f"cu: {pick['cu']}",
        f"fit_side: {run_side}",
        f"oversize_side: {over_side}",
        f"max_fit_side: {max_fit}",
        f"fit: {'match' if fit.get('ok') else 'mismatch'}" + ("" if max_abs is None else f" max_abs={max_abs}"),
        f"oversize: {over.get('reason') if over.get('ok') and over.get('reason') else 'not_accepted'}",
        f"dmesg_hits: {len(hits)}",
        *(f"fault_line: {line}" for line in hits[:8]),
        *(f"failure: {item}" for item in failures),
    ]
    core.emit(art, "\n".join(lines) + "\n")
    return core.PASS if not failures else core.FAIL

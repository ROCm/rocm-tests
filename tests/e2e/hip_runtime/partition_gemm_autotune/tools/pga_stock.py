# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Stock library GEMM on one compute partition mode, with every tuning variable unset.

Device count, CU count and HBM must match the mode first, and the run must leave no new cache file.
"""

from __future__ import annotations

import os
from pathlib import Path

import pga_core as core
from pga_low_clearance import bytes_for, choose_sides

PARTS = {"spx": 1, "dpx": 2, "qpx": 4, "cpx": 8}
DRM_CLASS = Path("/sys/class/drm")
DRM_PRIMARY_MINOR_CAP = 64  # card0..card63 is the primary DRM pool
AMD_PCI_VENDOR = "0x1002"
WORKER_TIMEOUT = 900
GEMM_SIDE_CAP = 2048


def count_non_amd_drm_cards(drm_root: Path = DRM_CLASS) -> int:
    """Non-AMD DRM cards (e.g. ASPEED BMC display, vendor 0x1a03) consuming primary minor slots."""
    count = 0
    for card in drm_root.glob("card*"):
        if not card.name[4:].isdigit():
            continue
        vendor_file = card / "device" / "vendor"
        if not vendor_file.exists():
            continue
        if vendor_file.read_text(encoding="utf-8").strip().lower() != AMD_PCI_VENDOR:
            count += 1
    return count


def expected_devices(gpus: int, parts: int, non_amd_drm_cards: int | None = None) -> int:
    """Devices the node should expose: gpus x parts, capped by the DRM minor pool."""
    wanted = gpus * parts
    if non_amd_drm_cards is None:
        non_amd_drm_cards = count_non_amd_drm_cards()
    return min(wanted, max(0, DRM_PRIMARY_MINOR_CAP - non_amd_drm_cards))


def choose_side(mem_bytes: int) -> int:
    """Largest multiple of 256 that uses at most a quarter of the slice, capped at 2048."""
    return choose_sides(mem_bytes)[0]


def mem_matches(got: int, expect: int) -> bool:
    if expect <= 0:
        return False
    return abs(int(got) - int(expect)) <= max(expect // 100, 1 << 20)


def full_gpu(spx_rows: list[dict]) -> tuple[int, int]:
    """CU count and HBM of an unpartitioned GPU, from the SPX device listing."""
    if not spx_rows:
        raise core.PreconditionError("the SPX listing has no device")
    cu, mem = int(spx_rows[0].get("cu") or 0), int(spx_rows[0].get("mem") or 0)
    if cu <= 0 or mem <= 0:
        raise core.PreconditionError("an SPX device did not report CU and HBM")
    for row in spx_rows[1:]:
        if int(row.get("cu") or 0) != cu or not mem_matches(int(row.get("mem") or 0), mem):
            raise core.PreconditionError("the SPX devices do not match each other")
    return cu, mem


def check_geometry(mode: str, rows: list[dict], gpus: int, full_cu: int, full_mem: int) -> dict:
    """Does the node expose ``gpus`` x parts devices of the right size for ``mode``?"""
    parts = PARTS[mode]
    expect_devices = expected_devices(gpus, parts)
    expect_cu, expect_mem = full_cu // parts, full_mem // parts
    failures = []
    if len(rows) != expect_devices:
        failures.append(f"{mode} device count {len(rows)}, expected {expect_devices}")
    for row in rows:
        cu, mem = int(row.get("cu") or 0), int(row.get("mem") or 0)
        if cu != expect_cu:
            failures.append(f"{mode} HIP {row['index']} has {cu} CU, expected {expect_cu}")
        if not mem_matches(mem, expect_mem):
            failures.append(f"{mode} HIP {row['index']} has {mem} bytes, expected {expect_mem}")
    return {
        "mode": mode,
        "ok": not failures,
        "devices": len(rows),
        "expected_devices": expect_devices,
        "cu": int(rows[0].get("cu") or 0) if rows else 0,
        "expected_cu": expect_cu,
        "mem": int(rows[0].get("mem") or 0) if rows else 0,
        "expected_mem": expect_mem,
        "hips": [int(row["index"]) for row in rows],
        "failures": failures,
    }


def gemm_worker(side: int, result: Path) -> int:
    import torch  # pylint: disable=import-outside-toplevel

    finite, close, error, max_abs = False, False, "", None
    set_env = [name for name in core.TUNING_ENV if os.environ.get(name)]
    if set_env:
        error = f"tuning env must stay unset: {', '.join(set_env)}"
    else:
        try:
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
    payload = {"role": "gemm", "side": side, "finite": finite, "close": close, "ok": ok, "error": error}
    if max_abs is not None:
        payload["max_abs_vs_fp32"] = max_abs
    print(f"gemm finite={finite} close={close} max_abs_vs_fp32={max_abs} error={error or '-'}")
    core.write_json(result, payload)
    return core.PASS if ok else core.FAIL


def _watch_files(watch: Path) -> set[str]:
    """Files under the watched directories; comgr keeps code objects, not tuning, so it is excluded."""
    comgr = watch / "cache" / "comgr"
    found = set()
    for name in ("cwd", "home", "tmp", "cache"):
        for path in (watch / name).rglob("*"):
            if path.is_file() and comgr not in path.parents:
                found.add(str(path.relative_to(watch)))
    return found


def stock_main(args) -> int:
    """Check the geometry of one mode, run a GEMM on every slice, and report."""
    mode = args.mode.lower()
    if mode not in PARTS:
        raise core.PreconditionError(f"unsupported mode {args.mode}")
    art = Path(args.art)
    watch, comgr = art / "watch", art / "comgr-cache"
    for name in ("cwd", "home", "tmp", "cache"):
        (watch / name).mkdir(parents=True, exist_ok=True)
    comgr.mkdir(parents=True, exist_ok=True)

    spx_rows = core.read_json(Path(args.spx_devices))
    full_cu, full_mem = full_gpu(spx_rows)
    rows = core.list_devices()
    geometry = check_geometry(mode, rows, len(spx_rows), full_cu, full_mem)
    core.write_json(art / "geometry.json", geometry)
    failures = list(geometry["failures"])
    print(f"full GPU cu={full_cu} mem={full_mem}; {mode.upper()} exposes {len(rows)} devices")

    before = _watch_files(watch)
    if geometry["ok"]:
        side = choose_side(int(geometry["mem"]))
        if bytes_for(side) >= int(geometry["mem"]) or side > GEMM_SIDE_CAP:
            failures.append(f"{mode.upper()} GEMM shape does not fit the slice")
        extra = {
            "HOME": str(watch / "home"),
            "TMPDIR": str(watch / "tmp"),
            "XDG_CACHE_HOME": str(watch / "cache"),
            "AMD_COMGR_CACHE_DIR": str(comgr),
        }
        for hip in geometry["hips"]:
            result = art / f"gemm-{hip}.json"
            argv = core.worker_argv("stock-worker", "--side", str(side), "--result", str(result))
            print(f"{mode.upper()} GEMM on HIP {hip}, side {side}")
            code = core.run_bounded(
                argv,
                core.child_env(hip, extra, core.TUNING_ENV),
                watch / "cwd",
                WORKER_TIMEOUT,
                art / f"gemm-{hip}.log",
            )
            if code != 0 or not result.is_file() or not core.read_json(result).get("ok"):
                failures.append(f"{mode.upper()} HIP {hip} GEMM missed the CPU reference (exit {code})")
    failures.extend(f"new tuning file: {name}" for name in sorted(_watch_files(watch) - before))

    lines = [
        f"verdict: {'PASS' if not failures else 'FAIL'}",
        f"{mode.upper()}: devices {geometry['devices']}/{geometry['expected_devices']} "
        f"cu {geometry['cu']}/{geometry['expected_cu']}",
        *(f"failure: {item}" for item in failures),
    ]
    core.emit(art, "\n".join(lines) + "\n")
    return core.PASS if not failures else core.FAIL

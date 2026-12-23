# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Cache reuse: a TunableOp CSV written in one compute mode must be used, unchanged, in another.

Each shape runs in its own process so a hung shape can be killed. No cache path is ever set.
"""

from __future__ import annotations

import array
import hashlib
import os
from pathlib import Path
import shutil
import time

import pga_core as core

# The library's own lookup path must stay in charge: none of these may be assigned.
CACHE_PATH_ENV = (
    "PYTORCH_TUNABLEOP_FILENAME",
    "HIPBLASLT_TUNING_FILE",
    "HIPBLASLT_TUNING_OVERRIDE_FILE",
    "TRITON_CACHE_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
)
SHAPES = ("1024,1024,1024", "4096,4096,4096", "8192,1024,8192", "1024,8192,8192", "2048,2048,16384")
MAX_TUNING_MS = 2000
SHAPE_TIMEOUT = 300
SOURCE_CSV = "csv_from_source_mode.csv"
BASELINE_CSV = "csv_from_destination_mode.csv"


def _env(names: tuple) -> dict:
    return {name: os.environ.get(name) for name in names}


def file_record(path: Path) -> dict:
    if not path.is_file():
        return {"path": str(path), "exists": False}
    return {
        "path": str(path.resolve()),
        "exists": True,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def classify_file(before: dict, after: dict) -> str:
    if not after["exists"]:
        return "no_file_after_run"
    if not before["exists"]:
        return "created_new_file"
    if before.get("sha256") == after.get("sha256"):
        return "left_existing_file_unchanged"
    return "rewrote_existing_file"


def csv_names(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.glob("tunableop*.csv"))


def _failure_kind(exc: BaseException) -> str:
    text = str(exc).lower()
    return "oom" if "out of memory" in text or "outofmemory" in text else "runtime_error"


def _finite(torch, result) -> bool:
    step = 1024
    for start in range(0, result.shape[0], step):
        if not bool(torch.isfinite(result[start : start + step]).all().item()):
            return False
    return True


def _fp32_check(torch, matrix_a, matrix_b, result, rtol: float, atol: float) -> dict:
    """Compare with a CPU fp32 GEMM when it is cheap, else with a fp32 GEMM of a corner on the GPU."""
    if matrix_a.shape[0] * matrix_b.shape[1] * matrix_a.shape[1] <= 1024**3:
        reference = matrix_a.float().cpu() @ matrix_b.float().cpu()
        got = result.float().cpu()
        kind = "full_fp32_cpu"
    else:
        rows, cols = min(128, result.shape[0]), min(128, result.shape[1])
        reference = matrix_a[:rows].float() @ matrix_b[:, :cols].float()
        got = result[:rows, :cols].float()
        kind = f"gpu_fp32_corner_{rows}x{cols}"
    return {
        "numeric_check": kind,
        "max_abs_vs_fp32": float((got - reference).abs().max().item()),
        "within_tolerance_vs_fp32": bool(torch.allclose(got, reference, rtol=rtol, atol=atol)),
    }


def _write_f32(result, path: Path, chunk: int = 1_000_000) -> int:
    """Write every output element as float32; the verdict compares this file, not a sample."""
    flat = result.detach().reshape(-1)
    count = int(flat.numel())
    with path.open("wb") as handle:
        for start in range(0, count, chunk):
            block = flat[start : start + chunk].float().cpu().contiguous()
            handle.write(block.numpy().tobytes())
    return count


def compare_f32_files(got_path: Path, base_path: Path, rtol: float, atol: float, chunk: int = 1_000_000) -> dict:
    """Compare two float32 dumps element by element."""
    if not got_path.is_file() or not base_path.is_file():
        return {"compared": False, "reason": "no_baseline_result", "coverage": "full"}
    got_bytes, base_bytes = got_path.stat().st_size, base_path.stat().st_size
    if got_bytes != base_bytes or got_bytes % 4 != 0 or got_bytes == 0:
        return {"compared": False, "reason": "sample_length_mismatch", "coverage": "full"}
    max_abs, within, seen = 0.0, True, 0
    with got_path.open("rb") as got_handle, base_path.open("rb") as base_handle:
        while True:
            got_raw, base_raw = got_handle.read(chunk * 4), base_handle.read(chunk * 4)
            if not got_raw and not base_raw:
                break
            got, base = array.array("f"), array.array("f")
            got.frombytes(got_raw)
            base.frombytes(base_raw)
            if len(got) != len(base):
                return {"compared": False, "reason": "sample_length_mismatch", "coverage": "full"}
            for sample, reference in zip(got, base, strict=True):
                delta = abs(sample - reference)
                max_abs = max(max_abs, delta)
                if delta > atol + rtol * abs(reference):
                    within = False
            seen += len(got)
    return {"compared": True, "max_abs": max_abs, "within_tolerance": within, "coverage": "full", "count": seen}


def _run_gemm(torch, args, shape_dir: Path) -> dict:
    """Two bf16 GEMMs of one shape: the first tunes, the second replays the chosen solution."""
    payload = {"m": args.m, "n": args.n, "k": args.k, "dtype": "bf16", "seed": args.seed, "finite": False}
    torch.manual_seed(args.seed)
    try:
        matrix_a = torch.randn(args.m, args.k, device="cuda", dtype=torch.bfloat16)
        matrix_b = torch.randn(args.k, args.n, device="cuda", dtype=torch.bfloat16)
    except RuntimeError as exc:
        return {**payload, "stage": "allocate", "failure": _failure_kind(exc), "error": str(exc)[:2000]}

    def timed_matmul():
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        product = matrix_a @ matrix_b
        end.record()
        torch.cuda.synchronize()
        return product, float(start.elapsed_time(end))

    try:
        result, payload["first_call_ms"] = timed_matmul()
    except RuntimeError as exc:
        return {**payload, "stage": "gemm", "failure": _failure_kind(exc), "error": str(exc)[:2000]}
    del result
    torch.cuda.empty_cache()
    try:
        result, payload["replay_ms"] = timed_matmul()
    except RuntimeError as exc:
        return {**payload, "stage": "replay", "failure": _failure_kind(exc), "error": str(exc)[:2000]}
    payload["finite"] = _finite(torch, result)
    payload.update(_fp32_check(torch, matrix_a, matrix_b, result, args.rtol, args.atol))
    result_path = shape_dir / "result.f32"
    payload["result_f32_count"] = _write_f32(result, result_path)
    if args.baseline_dir:
        base = Path(args.baseline_dir) / f"shape_{args.m}_{args.n}_{args.k}" / "result.f32"
        payload["versus_baseline"] = compare_f32_files(result_path, base, args.rtol, args.atol)
    payload["stage"] = "done"
    return payload


def shape_worker(args) -> int:
    """Run one shape with TunableOp on and the CSV left wherever the library puts it."""
    shape_dir = Path(args.art)
    shape_dir.mkdir(parents=True, exist_ok=True)
    workload: dict = {"m": args.m, "n": args.n, "k": args.k}
    path_env_before = _env(CACHE_PATH_ENV)
    try:
        import torch  # pylint: disable=import-outside-toplevel
        import torch.cuda.tunable as tunable  # pylint: disable=import-outside-toplevel
    except ImportError as exc:
        core.write_json(shape_dir / "shape.json", {**workload, "failure": "setup_error", "error": str(exc)})
        return core.PRECONDITION
    if not torch.cuda.is_available():
        core.write_json(shape_dir / "shape.json", {**workload, "failure": "setup_error", "error": "no GPU visible"})
        return core.PRECONDITION
    props = torch.cuda.get_device_properties(0)
    workload["device"] = {
        "name": props.name,
        "pci_domain_id": getattr(props, "pci_domain_id", None),
        "pci_bus_id": getattr(props, "pci_bus_id", None),
        "pci_device_id": getattr(props, "pci_device_id", None),
        "multi_processor_count": getattr(props, "multi_processor_count", None),
        "total_memory_bytes": int(getattr(props, "total_memory", 0)),
    }
    if os.environ.get("PYTORCH_TUNABLEOP_ENABLED") is None:
        tunable.enable(True)
    if os.environ.get("PYTORCH_TUNABLEOP_TUNING") is None:
        tunable.tuning_enable(True)
    tunable.set_max_tuning_duration(args.max_tuning_ms)
    if not tunable.is_enabled() or not tunable.tuning_is_enabled():
        core.write_json(
            shape_dir / "shape.json", {**workload, "failure": "setup_error", "error": "TunableOp stayed disabled"}
        )
        return core.PRECONDITION
    cwd = Path.cwd()
    started = time.time()
    gemm = _run_gemm(torch, args, shape_dir)
    workload["elapsed_sec"] = round(time.time() - started, 3)
    workload["gemm"] = gemm
    try:
        resolved = Path(tunable.get_filename())
        workload["tunableop_filename_resolved"] = str(resolved if resolved.is_absolute() else cwd / resolved)
    except (RuntimeError, ValueError, OSError) as exc:
        workload["filename_error"] = str(exc)
    code = 0
    if gemm.get("failure"):
        workload["failure"], workload["error"], code = gemm["failure"], gemm.get("error", ""), 1
    elif _env(CACHE_PATH_ENV) != path_env_before:
        workload["failure"], code = "cache_path_changed", 1
    core.write_json(shape_dir / "shape.json", workload)
    print(f"shape {args.m}x{args.n}x{args.k} stage={gemm.get('stage')} failure={gemm.get('failure')}")
    return code


def _load_shape(path: Path) -> dict:
    return core.read_json(path) if path.is_file() else {"failure": "missing"}


def _shape_outcome(work: Path, payload: dict, sha_at_start: str | None) -> tuple[str, str | None]:
    """How this shape left the CSV: created it, kept it as it was, or rewrote it."""
    filename = payload.get("tunableop_filename_resolved")
    names = csv_names(work)
    sha_after = None
    if filename and Path(filename).is_file():
        sha_after = file_record(Path(filename)).get("sha256")
    elif len(names) == 1:
        sha_after = file_record(work / names[0]).get("sha256")
    if sha_at_start is None and sha_after is not None:
        return "created_new_file", sha_after
    if sha_at_start is not None and sha_after == sha_at_start:
        return "left_existing_file_unchanged", sha_after
    if sha_after is not None:
        return "rewrote_existing_file", sha_after
    return "no_file_after_run", sha_after


def run_shapes(phase_dir: Path, work: Path, hip: int, baseline_dir: Path | None, seed: int) -> dict:
    """Run every shape in its own process and write ``shapes.json`` for the phase."""
    phase_dir.mkdir(parents=True, exist_ok=True)
    names_before = csv_names(work)
    records_before = {name: file_record(work / name) for name in names_before}
    rows, device = [], None
    for text in SHAPES:
        m, n, k = (int(part) for part in text.split(","))
        shape_dir = phase_dir / f"shape_{m}_{n}_{k}"
        shape_dir.mkdir(parents=True, exist_ok=True)
        argv = core.worker_argv(
            "cache-shape", "--m", str(m), "--n", str(n), "--k", str(k), "--art", str(shape_dir), "--seed", str(seed)
        )
        if baseline_dir is not None:
            argv += ["--baseline-dir", str(baseline_dir)]
        current = csv_names(work)
        sha_at_start = file_record(work / current[0]).get("sha256") if len(current) == 1 else None
        rc = core.run_bounded(argv, core.child_env(hip), work, SHAPE_TIMEOUT)
        if rc == 124:
            core.write_json(
                shape_dir / "shape.json",
                {
                    "m": m,
                    "n": n,
                    "k": k,
                    "failure": "hang",
                    "stage": "timeout",
                    "error": f"Shape process exceeded {SHAPE_TIMEOUT}s and was killed.",
                },
            )
        payload = _load_shape(shape_dir / "shape.json")
        if rc == 124:
            payload["failure"] = "hang"
        payload["returncode"] = rc
        payload["file_outcome"], payload["file_sha_after"] = _shape_outcome(work, payload, sha_at_start)
        payload["file_sha_before"] = sha_at_start
        device = device or payload.get("device")
        rows.append(payload)
        print(f"recorded {m}x{n}x{k} outcome={payload['file_outcome']} failure={payload.get('failure')}")
    names_after = csv_names(work)
    reported = next(
        (r["tunableop_filename_resolved"] for r in reversed(rows) if r.get("tunableop_filename_resolved")),
        str((work / names_after[0]).resolve()) if len(names_after) == 1 else None,
    )
    after = file_record(Path(reported)) if reported else {"exists": False}
    before = records_before.get(Path(reported).name, {"exists": False}) if reported else {"exists": False}
    summary = {
        "device": device,
        "shapes": rows,
        "natural_file_outcome": classify_file(before, after),
        "setup_error": device is None and any(r.get("failure") == "setup_error" for r in rows),
    }
    core.write_json(phase_dir / "shapes.json", summary)
    print(f"phase_outcome={summary['natural_file_outcome']} file={reported}")
    return summary


def _pci_field(device: dict, key: str) -> int | None:
    value = device.get(key)
    if value is None:
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return 0 if key == "pci_device_id" and number > 31 else number


def same_physical_gpu(left: dict, right: dict) -> bool:
    """Same PCI domain, bus and device. A missing bus is not a match; a missing domain or device is 0."""
    left_bus, right_bus = _pci_field(left, "pci_bus_id"), _pci_field(right, "pci_bus_id")
    if left_bus is None or right_bus is None:
        return False
    return (
        _pci_field(left, "pci_domain_id") or 0,
        left_bus,
        _pci_field(left, "pci_device_id") or 0,
    ) == (
        _pci_field(right, "pci_domain_id") or 0,
        right_bus,
        _pci_field(right, "pci_device_id") or 0,
    )


def pick_slice(source_device: dict, rows: list[dict]) -> int:
    """HIP index of the lowest-numbered slice of the source GPU after the mode switch."""
    bus = _pci_field(source_device, "pci_bus_id")
    full_cu = source_device.get("multi_processor_count")
    if bus is None or full_cu is None:
        raise core.PreconditionError("the source phase did not record the GPU's PCI address and CU count")
    domain = _pci_field(source_device, "pci_domain_id") or 0
    dev = _pci_field(source_device, "pci_device_id") or 0
    found = [
        row
        for row in rows
        if row["pci"] == bus
        and (row["domain"] or 0) == domain
        and (row["dev"] or 0) == dev
        and (row["cu"] or 0) < int(full_cu)
    ]
    if not found:
        raise core.PreconditionError("no partition slice of the source GPU is visible after the mode switch")
    return int(sorted(found, key=lambda row: row["index"])[0]["index"])


def _park_single_csv(work: Path, destination: Path) -> str:
    names = csv_names(work)
    if len(names) != 1:
        raise core.PreconditionError(f"expected one TunableOp CSV in the work directory, found {len(names)}")
    shutil.move(str(work / names[0]), str(destination))
    return names[0]


def phase_main(args) -> int:
    """One phase: ``source`` tunes, ``baseline`` tunes fresh in the new mode, ``foreign`` reuses the source CSV."""
    art = Path(args.art)
    work = art / "work"
    work.mkdir(parents=True, exist_ok=True)
    state_path = art / "state.json"
    state = core.read_json(state_path) if state_path.is_file() else {}
    baseline_dir = None
    if args.tag == "source":
        hip = 0
    elif args.tag == "baseline":
        source = core.read_json(art / "source" / "shapes.json")
        hip = pick_slice(source["device"] or {}, core.list_devices())
        state["slice_index"] = hip
    else:
        hip = int(state["slice_index"])
        shutil.copy2(art / SOURCE_CSV, work / state["source_csv_name"])
        baseline_dir = art / "baseline"
    print(f"phase {args.tag} on HIP {hip}")
    summary = run_shapes(art / args.tag, work, hip, baseline_dir, core.SEED)
    if args.tag == "source":
        state["source_csv_name"] = _park_single_csv(work, art / SOURCE_CSV)
    elif args.tag == "baseline":
        _park_single_csv(work, art / BASELINE_CSV)
    core.write_json(state_path, state)
    return core.PRECONDITION if summary["setup_error"] else core.PASS


def _index(path: Path) -> dict[str, dict]:
    payload = core.read_json(path)
    return {f"{row['m']},{row['n']},{row['k']}": row for row in payload.get("shapes", [])}


def _gemm(row: dict) -> dict:
    return row.get("gemm") or {}


_FOREIGN_FAILURES = {
    "oom": "FOREIGN_USE_OOM",
    "hang": "FOREIGN_USE_HANG",
    "runtime_error": "FOREIGN_USE_RUNTIME_ERROR",
}


def classify_shape(baseline: dict, foreign: dict) -> str:
    """Judge one shape: was the foreign CSV used, and did the result stay valid?"""
    base_gemm, foreign_gemm = _gemm(baseline), _gemm(foreign)
    base_fail = baseline.get("failure") or base_gemm.get("failure")
    foreign_fail = foreign.get("failure") or foreign_gemm.get("failure")
    base_done = base_fail is None and base_gemm.get("stage") == "done"
    foreign_done = foreign_fail is None and foreign_gemm.get("stage") == "done"
    if not base_done and foreign_fail in {"oom", "hang"}:
        return "both_failed"
    if not base_done:
        return "baseline_failed"
    if foreign_fail in _FOREIGN_FAILURES:
        return _FOREIGN_FAILURES[foreign_fail]
    if foreign_fail is not None or not foreign_done:
        return "INCONCLUSIVE"
    if base_gemm.get("finite") and foreign_gemm.get("finite") is False:
        return "FOREIGN_USE_NONFINITE"
    base_fp32, foreign_fp32 = base_gemm.get("within_tolerance_vs_fp32"), foreign_gemm.get("within_tolerance_vs_fp32")
    if base_fp32 is False:
        return "both_failed" if foreign_fp32 is False else "baseline_failed"
    if foreign_fp32 is False:
        return "FOREIGN_USE_MISMATCH"
    versus = foreign_gemm.get("versus_baseline") or {}
    if versus.get("coverage") != "full" or not versus.get("compared"):
        return "INCONCLUSIVE"
    if versus.get("within_tolerance") is False:
        return "FOREIGN_USE_MISMATCH"
    if foreign.get("file_outcome") == "left_existing_file_unchanged":
        return "USED_OK"
    if foreign.get("file_outcome") in {"rewrote_existing_file", "created_new_file"}:
        return "RETUNED"
    return "INCONCLUSIVE"


def direction_verdict(rows: list[dict]) -> tuple[str, int]:
    """Pass only when the foreign file was kept and every judged GEMM stayed valid."""
    labels = [str(row["classification"]) for row in rows]
    if any(label.startswith("FOREIGN_USE_") for label in labels):
        return "USE_BROKEN", core.FAIL
    judged = [label for label in labels if label != "both_failed"]
    if judged and all(label == "USED_OK" for label in judged):
        return "USED_WITHOUT_BREAK", core.PASS
    if judged and all(label == "RETUNED" for label in judged):
        return "NOT_REUSED", core.FAIL
    if judged and set(judged) == {"USED_OK", "RETUNED"}:
        return "MIXED", core.FAIL
    return "INCONCLUSIVE", core.PRECONDITION


def _ms(value) -> str:
    return "-" if value is None else f"{float(value):.3f}"


def _max_abs(row: dict) -> str:
    versus = row.get("versus_baseline") or {}
    if not versus.get("compared") or versus.get("max_abs") is None:
        return "-"
    return f"{float(versus['max_abs']):.3g}"


def report_main(args) -> int:
    """Combine the three phases into the verdict and print the per-shape table."""
    art = Path(args.art)
    baseline, foreign = _index(art / "baseline" / "shapes.json"), _index(art / "foreign" / "shapes.json")
    source_summary = core.read_json(art / "source" / "shapes.json")
    foreign_summary = core.read_json(art / "foreign" / "shapes.json")
    rows = []
    for key in _index(art / "source" / "shapes.json"):
        base_row, foreign_row = baseline.get(key, {}), foreign.get(key, {})
        rows.append(
            {
                "shape": key.replace(",", "x"),
                "classification": classify_shape(base_row, foreign_row),
                "baseline_replay_ms": _gemm(base_row).get("replay_ms"),
                "foreign_replay_ms": _gemm(foreign_row).get("replay_ms"),
                "versus_baseline": _gemm(foreign_row).get("versus_baseline"),
                "foreign_file_outcome": foreign_row.get("file_outcome"),
            }
        )
    verdict, code = direction_verdict(rows)
    source_device, foreign_device = source_summary.get("device") or {}, foreign_summary.get("device") or {}
    changed = (
        source_device.get("multi_processor_count") is not None
        and foreign_device.get("multi_processor_count") is not None
        and (
            int(foreign_device["multi_processor_count"]) != int(source_device["multi_processor_count"])
            or int(foreign_device.get("total_memory_bytes") or 0) != int(source_device.get("total_memory_bytes") or 0)
        )
    )
    if verdict != "INCONCLUSIVE" and not (same_physical_gpu(source_device, foreign_device) and changed):
        verdict, code = "WRONG_DEVICE", core.PRECONDITION
    lines = [
        f"verdict: {verdict}",
        f"direction: {args.original} file used on {args.target}",
        f"memory: {args.memory or '-'}",
        f"file: {foreign_summary.get('natural_file_outcome') or '-'}",
        "",
        "shape                result                  fresh_ms  foreign_ms  max_abs  file",
    ]
    for row in rows:
        lines.append(
            f"{row['shape']:<20} {row['classification']:<22} {_ms(row['baseline_replay_ms']):>8} "
            f"{_ms(row['foreign_replay_ms']):>11} {_max_abs(row):>8}  {row['foreign_file_outcome'] or '-'}"
        )
    core.emit(art, "\n".join(lines) + "\n")
    return code

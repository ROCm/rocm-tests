# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Decoded Advanced Thread Trace (ATT) payload validation.

ATT's real payload is a decoded directory tree rather than only metadata artefacts::

    <output_dir>/<host>/<pid>_..._shader_engine_<se>_<dispatch>.att   raw trace
    <output_dir>/<host>/<pid>_results.json                            att_filenames
    <output_dir>/ui_output_agent_<agent>_dispatch_<n>/
        filenames.json                                                wave manifest
        se<N>_sm<N>_sl<N>_wv<N>.json                                  per-wave trace

Everything keys on the decoded payload, never the metadata artefact alone: ``rocprofv3`` can exit 0 having written a
results DB that passes ``PRAGMA integrity_check`` and is empty.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path
import re

from tests.common.profiler.validators.base import Checks

UI_OUTPUT_GLOB = "ui_output_agent_*"
UI_OUTPUT_DIR_RE = re.compile(r"ui_output_agent_(\d+)_dispatch_(\d+)$")

# Existence is checked for every wave file listed in the manifest (a cheap stat), but full content parsing is capped:
# a 5s single-SE capture decodes ~6000 wave files, and parsing all of them dominates test runtime without adding signal.
WAVE_CONTENT_SAMPLE_LIMIT = 25


def _iter_wave_filenames(wave_filenames: dict) -> Iterator[tuple[str, str, int, int]]:
    """Flatten the nested SE -> SM -> SL -> WV manifest into ``(coord, filename, begin, end)`` tuples."""
    for se, sm_dict in wave_filenames.items():
        for sm, sl_dict in sm_dict.items():
            for sl, wv_dict in sl_dict.items():
                for wv, entry in wv_dict.items():
                    yield f"se{se}_sm{sm}_sl{sl}_wv{wv}", entry[0], entry[1], entry[2]


def find_ui_output_dirs(output_dir: str | Path) -> list[Path]:
    """Locate decoded ATT directories anywhere under *output_dir*."""
    root = Path(output_dir)
    if not root.is_dir():
        return []
    return sorted(p for p in root.rglob(UI_OUTPUT_GLOB) if p.is_dir())


def count_wave_files(output_dir: str | Path) -> int:
    """Total per-wave JSON files on disk across all decoded ATT directories."""
    root = Path(output_dir)
    if not root.is_dir():
        return 0
    return sum(1 for ui_dir in find_ui_output_dirs(root) for _ in ui_dir.glob("se*_sm*_sl*_wv*.json"))


def find_raw_att_files(output_dir: str | Path) -> list[Path]:
    """Raw ``.att`` trace files under *output_dir* (presence alone does not prove decoding succeeded)."""
    root = Path(output_dir)
    if not root.is_dir():
        return []
    return sorted(root.rglob("*.att"))


def validate_att_payload(
    output_dir: str | Path,
    checks: Checks,
    *,
    label: str = "",
    results_json_path: str | Path | None = None,
) -> bool:
    """Validate a complete decoded ATT payload under *output_dir* and record findings on *checks*.

    Accumulates every defect rather than raising, so a caller can validate several attach cycles and report all
    failures at once. *label* disambiguates cycles in multi-cycle tests.
    """
    tag = f" [{label}]" if label else ""
    before = len(checks.findings)

    ui_dirs = find_ui_output_dirs(output_dir)
    if not ui_dirs:
        raw = [p.name for p in find_raw_att_files(output_dir)]
        checks.check(
            "att decoded dirs",
            False,
            f"No {UI_OUTPUT_GLOB} directory under {output_dir}{tag}: the ATT decoder produced no output. "
            f"Raw .att files present: {raw}",
        )
        return False
    checks.check("att decoded dirs", True, "")

    total_waves_checked = sum(_validate_ui_output_dir(ui_dir, checks, tag) for ui_dir in ui_dirs)

    if total_waves_checked == 0:
        checks.check(
            "att waves parsed",
            False,
            f"No wave file content could be parsed under {output_dir}{tag}: manifests listed waves but none readable",
        )
    else:
        checks.check("att waves parsed", True, "")

    if results_json_path is not None:
        _validate_att_filenames_resolve(results_json_path, output_dir, checks, tag)

    return len(checks.findings) == before


def _validate_ui_output_dir(ui_dir: Path, checks: Checks, tag: str) -> int:
    """Validate one ``ui_output_agent_*`` directory and return the number of wave files parsed."""
    if not UI_OUTPUT_DIR_RE.search(ui_dir.name):
        checks.check(
            "att dir name",
            False,
            f"Decoded ATT directory '{ui_dir.name}'{tag} does not match 'ui_output_agent_<agent>_dispatch_<n>'",
        )

    manifest_path = ui_dir / "filenames.json"
    if not manifest_path.is_file():
        checks.check("att manifest", False, f"filenames.json missing in {ui_dir}{tag}")
        return 0

    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        checks.check("att manifest", False, f"Could not parse {manifest_path}{tag}: {exc}")
        return 0

    wave_filenames = manifest.get("wave_filenames") or {}
    if not wave_filenames:
        checks.check("att manifest", False, f"wave_filenames is empty in {manifest_path}{tag}: no wave data decoded")
        return 0

    try:
        entries = list(_iter_wave_filenames(wave_filenames))
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        checks.check(
            "att manifest",
            False,
            f"wave_filenames in {manifest_path}{tag} does not match expected SE/SM/SL/WV [file, begin, end]: {exc}",
        )
        return 0

    missing = [(coord, name) for coord, name, _, _ in entries if not (ui_dir / name).is_file()]
    if missing:
        shown = ", ".join(f"{c}->{n}" for c, n in missing[:5])
        suffix = " ..." if len(missing) > 5 else ""
        checks.check(
            "att wave files exist",
            False,
            f"{len(missing)} of {len(entries)} wave files listed in {manifest_path.name} do not exist on disk"
            f"{tag}: {shown}{suffix}",
        )
    else:
        checks.check("att wave files exist", True, "")

    checked = 0
    for coord, name, begin, end in entries:
        if checked >= WAVE_CONTENT_SAMPLE_LIMIT:
            break
        wave_file = ui_dir / name
        if not wave_file.is_file():
            continue
        checked += 1
        _validate_wave_file(wave_file, coord, begin, end, checks, tag)
    return checked


def _validate_wave_file(
    wave_file: Path,
    coord: str,
    begin: int,
    end: int,
    checks: Checks,
    tag: str,
) -> None:
    """Assert one per-wave JSON carries a real instruction trace matching the manifest timestamps."""
    try:
        wave_data = json.loads(wave_file.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        checks.check("att wave parse", False, f"Could not parse wave file {wave_file}{tag}: {exc}")
        return

    if not isinstance(wave_data, dict) or "wave" not in wave_data:
        keys = list(wave_data.keys()) if isinstance(wave_data, dict) else type(wave_data).__name__
        checks.check(
            "att wave schema",
            False,
            f"Wave file {wave_file.name}{tag} ({coord}) has no 'wave' key; top-level: {keys}",
        )
        return

    wave = wave_data["wave"]
    if not isinstance(wave, dict):
        checks.check(
            "att wave schema",
            False,
            f"Wave file {wave_file.name}{tag} ({coord}) has non-object 'wave' of type {type(wave).__name__}",
        )
        return

    if not wave.get("instructions"):
        checks.check(
            "att wave instructions",
            False,
            f"Wave file {wave_file.name}{tag} ({coord}) has an empty instruction trace",
        )
        return

    if wave.get("begin") != begin or wave.get("end") != end:
        checks.check(
            "att wave timestamps",
            False,
            f"Wave file {wave_file.name}{tag} ({coord}) timestamps disagree with manifest: "
            f"file={wave.get('begin')}/{wave.get('end')}, manifest={begin}/{end}",
        )
        return

    checks.check("att wave content", True, "")


def _validate_att_filenames_resolve(
    results_json_path: str | Path,
    output_dir: str | Path,
    checks: Checks,
    tag: str,
) -> None:
    """Assert ``results.json`` advertises ``strings.att_filenames`` and each path resolves on disk."""
    path = Path(results_json_path)
    if not path.is_file():
        checks.check("att results json", False, f"results JSON {results_json_path} not found{tag}")
        return

    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        checks.check("att results json", False, f"Could not parse {results_json_path}{tag}: {exc}")
        return

    tool = data.get("rocprofiler-sdk-tool")
    if isinstance(tool, list):
        tool = tool[0] if tool else {}
    if not isinstance(tool, dict):
        checks.check(
            "att results json",
            False,
            f"rocprofiler-sdk-tool in {path.name}{tag} is a {type(tool).__name__}, expected object or list of objects",
        )
        return

    strings = tool.get("strings")
    if not isinstance(strings, dict):
        checks.check("att results json", False, f"strings section missing or malformed in {path.name}{tag}")
        return

    att_filenames = strings.get("att_filenames")
    if not att_filenames:
        checks.check(
            "att results json",
            False,
            f"strings.att_filenames missing or empty in {path.name}{tag}: rocprofv3 did not record any ATT capture",
        )
        return

    # Resolve each recorded path as written, relative to results.json, or relative to output_dir (no basename fallback).
    bases = (path.parent, Path(output_dir))
    unresolved = []
    for entry in att_filenames:
        name = entry if isinstance(entry, str) else str(entry)
        candidate = Path(name)
        if candidate.is_file() or any((base / candidate).is_file() for base in bases):
            continue
        unresolved.append(name)

    if unresolved:
        checks.check(
            "att filenames resolve",
            False,
            f"{len(unresolved)} of {len(att_filenames)} att_filenames entries in {path.name}{tag} "
            f"do not resolve on disk: {unresolved[:5]}",
        )
    else:
        checks.check("att filenames resolve", True, "")

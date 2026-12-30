# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Text reports for the ROCm tarball and pip install sanity tests."""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# An in-place tree without these is not a usable install.
CORE_TOOLS = ("amd-smi", "hipcc", "rocminfo")


def summary_line(report: dict) -> str:
    return " ".join(f"{k}={report['counts'][k]}" for k in ("PASS", "FAIL", "SKIP", "MISSING"))


def log_sanity(mode: str, report: dict) -> None:
    """Log the summary and the advisory findings (absent tools, ldd, amdsmi packaging)."""
    logger.info(
        "%s %s tree %s (ROCm %s, GPU=%s): %s",
        mode,
        report["channel"],
        report["prefix"],
        report.get("rocm_version") or "?",
        report["has_gpu"],
        summary_line(report),
    )
    missing = [b["name"] for b in report["binaries"] if b["status"] == "MISSING"]
    if missing:
        logger.info("not in tree: %s", ", ".join(missing))
    excused = [b["name"] for b in report["binaries"] if b.get("policy_reason")]
    if excused:
        logger.info("not shipped by this channel by design: %s", ", ".join(excused))
    for entry in report["binaries"]:
        if entry.get("ldd_missing"):
            logger.warning("%s: ldd cannot resolve %s (advisory)", entry["name"], ", ".join(entry["ldd_missing"]))
    packaging = report.get("amdsmi_packaging") or {}
    logger.info("amdsmi packaging (advisory): %s", packaging.get("counts"))
    for check in packaging.get("checks", []):
        if check["verdict"] == "FAIL":
            logger.warning("amdsmi packaging: %s -- %s (advisory)", check["name"], check["evidence"])


def sanity_problems(report: dict) -> list[str]:
    """Errors plus the reason behind each failed tool."""
    problems = list(report["errors"])
    for entry in report["binaries"]:
        if entry["status"] != "FAIL":
            continue
        if entry.get("version_probe_failure"):
            problems.append(f"{entry['name']}: version probe could not run: {entry['version_probe_failure']}")
        problems.extend(f"{entry['name']}: version output broke rule: {msg}" for msg in entry["version_rule_failures"])
        problems.extend(
            f"{entry['name']}: `{s['cmd']}` exit {s['rc']}: {s['stderr_head'] or s['stdout_head']}"
            for s in entry["samples"]
            if s["status"] == "FAIL"
        )
    return problems


def missing_core(report: dict) -> list[str]:
    """Core tools the tree does not have."""
    return [b["name"] for b in report["binaries"] if b["name"] in CORE_TOOLS and b["status"] == "MISSING"]


def sanity_report_text(report: dict) -> str:
    counts = report["counts"]
    lines = [
        "ROCm binary sanity check",
        "=" * 60,
        f"prefix:    {report['prefix']}",
        *(f"extra_root: {r}" for r in report.get("extra_roots", [])),
        f"gpu_present: {report['has_gpu']}",
        "skip_gpu_commands: False",
        f"binaries_checked: {len(report['binaries'])}",
        f"opencl_driver: {report.get('opencl_driver') or '(not pinned to this prefix)'}",
        f"opencl_scope:  {report.get('opencl_detail', '')}",
        "",
        f"summary:   PASS={counts['PASS']}  FAIL={counts['FAIL']}  SKIP={counts['SKIP']}  MISSING={counts['MISSING']}",
        "",
    ]
    by_component: dict[str, list[dict]] = {}
    for entry in report["binaries"]:
        by_component.setdefault(entry["component"], []).append(entry)
    for comp in sorted(by_component):
        lines += ["-" * 60, f"component: {comp}", "-" * 60]
        for entry in by_component[comp]:
            lines.append(f"  [{entry['status']:<4}] {entry['name']}")
            if entry["path"]:
                lines.append(f"     path:    {entry['path']}")
            if entry.get("version"):
                lines.append(f"     version: {entry['version']}")
            if entry.get("version_probe_failure"):
                lines.append(f"     [FAIL] version probe could not run: {entry['version_probe_failure']}")
            for why in entry.get("version_rule_failures", []):
                lines.append(f"     [FAIL] version output broke rule: {why} (generic content rule)")
            if entry.get("ldd_missing"):
                lines.append(f"     ldd:     MISSING {', '.join(entry['ldd_missing'])}")
            for sample in entry["samples"]:
                head = (sample.get("stdout_head") or sample.get("stderr_head") or "").strip().splitlines()[:1]
                lines.append(
                    f"     [{sample['status']:<4}] {sample['cmd']}  -> rc={sample.get('rc', '?')}  "
                    f"{(head[0] if head else '')[:120]}"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def amdsmi_report_text(report: dict) -> str:
    packaging = report["amdsmi_packaging"]
    rows = packaging.get("checks", [])
    body = "\n".join(
        f"{r['verdict']:4}  {r['name']}" + (f"\n        {r['evidence']}" if r["evidence"] else "") for r in rows
    )
    return (
        f"amdsmi packaging checks - channel={report['channel']}\nprefix: {report['prefix']}\n\n"
        f"{body}\n\n{packaging.get('counts', {})}\n"
    )


def write_reports(report: dict, out_dir: Path) -> list[Path]:
    """Write ``sanity_report.txt`` and ``amdsmi_packaging.txt``; return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sanity = out_dir / "sanity_report.txt"
    sanity.write_text(sanity_report_text(report), encoding="utf-8")
    written = [sanity]
    if report.get("amdsmi_packaging"):
        amdsmi = out_dir / "amdsmi_packaging.txt"
        amdsmi.write_text(amdsmi_report_text(report), encoding="utf-8")
        written.append(amdsmi)
    return written


def write_files(files: dict[str, str], out_dir: Path) -> list[Path]:
    """Write install-step text files (``name -> content``); return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, content in sorted(files.items()):
        path = out_dir / Path(name).name
        path.write_text(content, encoding="utf-8")
        written.append(path)
    return written

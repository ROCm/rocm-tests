# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Pass rules for the rocprof-compute roofline HTML stable-frame check.

The installed rocprof-compute binary must open two workloads on one
decade-aligned frame taken from roofline.csv. Kernel coordinates may differ.
They must not be the thing that chooses the axes.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from pathlib import Path
from typing import Any

STABLE_SUBTITLE = "Axes fixed to this GPU"
FALLBACK_SUBTITLE = "Default axes - benchmark ceilings unavailable"
MACHINE_X_LOW = 0.01

_MODEL_RE = re.compile(
    r'<script id="roofline-model" type="application/json">(.*?)</script>',
    re.DOTALL,
)


class FrameCheckError(AssertionError):
    """One or more roofline HTML frame rules failed."""


def extract_model(html: str) -> dict[str, Any]:
    """Return the embedded roofline-model JSON."""
    match = _MODEL_RE.search(html)
    if match is None:
        raise FrameCheckError("empirRoof HTML has no roofline-model script")
    payload = match.group(1).replace("<\\/", "</")
    try:
        model = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise FrameCheckError(f"roofline-model JSON is not parseable: {exc}") from exc
    if not isinstance(model, dict):
        raise FrameCheckError("roofline-model JSON is not an object")
    return model


def _is_power_of_ten(value: float) -> bool:
    if not math.isfinite(value) or value <= 0:
        return False
    log_value = math.log10(value)
    return math.isclose(log_value, round(log_value), rel_tol=0, abs_tol=1e-6)


def _edge_pair(frame: dict[str, Any], key: str) -> tuple[float, float]:
    raw = frame.get(key)
    if not isinstance(raw, list) or len(raw) != 2:
        raise FrameCheckError(f"frame.{key} must be a pair of bounds")
    try:
        low = float(raw[0])
        high = float(raw[1])
    except (TypeError, ValueError) as exc:
        raise FrameCheckError(f"frame.{key} bounds are not numeric") from exc
    return low, high


def frame_problems(html: str, csv_text: str) -> list[str]:
    """Return a list of rule violations for one HTML file and its roofline.csv."""
    problems: list[str] = []
    try:
        model = extract_model(html)
    except FrameCheckError as exc:
        return [str(exc)]

    frame = model.get("frame")
    if not isinstance(frame, dict):
        return ["HTML model has no frame object"]

    try:
        x_low, x_high = _edge_pair(frame, "x")
        y_low, y_high = _edge_pair(frame, "y")
    except FrameCheckError as exc:
        return [str(exc)]

    if not math.isclose(x_low, MACHINE_X_LOW, rel_tol=0, abs_tol=1e-9):
        problems.append(f"frame.x[0] is {x_low}, expected {MACHINE_X_LOW}")
    if not x_low < x_high:
        problems.append(f"frame.x is not increasing: {[x_low, x_high]}")
    if not y_low < y_high:
        problems.append(f"frame.y is not increasing: {[y_low, y_high]}")
    for label, edge in (
        ("x[0]", x_low),
        ("x[1]", x_high),
        ("y[0]", y_low),
        ("y[1]", y_high),
    ):
        if not _is_power_of_ten(edge):
            problems.append(f"frame.{label}={edge} is not a power of ten")

    if FALLBACK_SUBTITLE in html and csv_has_device_row(csv_text):
        problems.append(
            "subtitle says benchmark ceilings are unavailable while "
            "roofline.csv has a device row"
        )
    if STABLE_SUBTITLE not in html:
        problems.append(f"subtitle does not contain {STABLE_SUBTITLE!r}")
    return problems


def frames_equal(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Return True when both frames use identical four bounds."""
    try:
        left_x = _edge_pair(left, "x")
        right_x = _edge_pair(right, "x")
        left_y = _edge_pair(left, "y")
        right_y = _edge_pair(right, "y")
    except FrameCheckError:
        return False
    for actual, expected in zip(left_x + left_y, right_x + right_y):
        if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-9):
            return False
    return True


def kernel_signature(model: dict[str, Any]) -> set[tuple[str, str, float, float]]:
    """Return (name, peak, ai, perf) tuples for all kernel data points."""
    signature: set[tuple[str, str, float, float]] = set()
    kernels = model.get("kernels")
    if not isinstance(kernels, list):
        return signature
    for kernel in kernels:
        if not isinstance(kernel, dict):
            continue
        name = str(kernel.get("name", ""))
        points = kernel.get("points")
        if not isinstance(points, list):
            continue
        for point in points:
            if not isinstance(point, dict):
                continue
            try:
                signature.add(
                    (
                        name,
                        str(point.get("peak", "")),
                        float(point["ai"]),
                        float(point["perf"]),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
    return signature


def workloads_differ(
    left: set[tuple[str, str, float, float]],
    right: set[tuple[str, str, float, float]],
) -> bool:
    """Return True when names or plotted coordinates differ between the two workloads."""
    if not left or not right:
        return False
    left_names = {item[0] for item in left}
    right_names = {item[0] for item in right}
    left_coords = {(item[2], item[3]) for item in left}
    right_coords = {(item[2], item[3]) for item in right}
    return left_names != right_names or left_coords != right_coords


def csv_has_device_row(csv_text: str) -> bool:
    """Return True when roofline.csv has a data row whose device field is an integer."""
    reader = csv.reader(io.StringIO(csv_text))
    try:
        header = next(reader)
    except StopIteration:
        return False
    if not header or header[0].strip().lower() != "device":
        return False
    for row in reader:
        if not row or not row[0].strip():
            continue
        device = row[0].strip()
        if device.lstrip("-").isdigit():
            return True
    return False


def select_empir_report(names: list[str], datatype: str | None) -> str:
    """Return the empirRoof HTML path written by this analyze invocation.

    Current rocprof-compute overwrites empirRoof_gpu-0.html. An older binary
    that still accepts --roofline-data-type writes empirRoof_gpu-0_FP32.html
    alongside the earlier file.
    """
    htmls = sorted(
        name
        for name in names
        if Path(name).name.startswith("empirRoof_gpu-") and name.endswith(".html")
    )
    if datatype:
        matched = [name for name in htmls if Path(name).stem.endswith(f"_{datatype}")]
        if len(matched) == 1:
            return matched[0]
        if len(matched) > 1:
            raise FrameCheckError(f"more than one empirRoof HTML for {datatype}: {matched}")
    if len(htmls) == 1:
        return htmls[0]
    raise FrameCheckError(f"expected one empirRoof HTML for {datatype or 'the analyze'}, found {htmls}")


def precisions(model: dict[str, Any]) -> list[str]:
    """Return the precision list from a roofline model dict."""
    raw = model.get("precisions")
    if not isinstance(raw, list):
        return []
    return [str(item) for item in raw]

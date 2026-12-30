# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""test_hipblaslt_row_coherence.py -- identical input rows must give identical GEMM output rows.

For ``C = A @ B``, bitwise identical rows of A must give bitwise identical rows of C.
hipBLASLt breaks this when a kernel sums over K in an order that depends on the row
position. The error is tiny, but it reorders exact ties and so changes retrieval ranking.

Both tests use the default PyTorch path. PyTorch is row-major, so hipBLASLt receives a
swapped call in which the user's rows are the N dimension.

Source script:
    tests/e2e/hipblaslt/src/row_coherence_workload.py

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/hipblaslt/:
    hw.gpu, layer.math_lib, ci.nightly, e2e.stack, os.linux

Explicit markers per test function:
    runtime.fast

Supported GPU architectures: gfx950 (MI350X, MI355X).

By default the tests use the provisioned PyTorch wheel. To test the PyTorch of a ROCm
image instead, let the framework pull and start it:
    pytest <this file> --gpu-arch gfx950 --container-mode --container-image <image>

PyTorch wheels ship their own hipBLASLt and load it ahead of the one under --rock-dir.
Every assertion on the measured results therefore names the library that was tested.
"""

from __future__ import annotations

import base64
import json
import pathlib
import shlex

import pytest

from framework.reporting.allure_reporter import attach_text
from tests.common.ml_provisioning.workload import workload_failure_detail

_SRC = pathlib.Path(__file__).parent / "src" / "row_coherence_workload.py"
_RESULT_PREFIX = "ROW_COHERENCE_JSON="
_NUM_SHAPES = 7

# Upper limits for the relative L2 error against a CPU fp64 reference. They only reject
# wrong output (zeros, constants); they are not accuracy targets.
_MAX_REL_ERR = {"fp32": 1e-5, "xf32": 1e-2, "fp64": 1e-12}


def _run_workload(target_executor, python: str, mode: str, arch: str) -> dict:
    """Run the workload on the execution node and return its JSON result.

    The script is sent as base64, so it needs no shared path on remote nodes. ``timeout``
    stops a hung workload on the node itself, before the executor gives up on it.
    Skips when the GPU that ran the workload is not *arch*.
    """
    b64 = base64.b64encode(_SRC.read_bytes()).decode()
    script = (
        "D=$(mktemp -d) && trap 'rm -rf \"$D\"' EXIT && "
        f'echo {b64} | base64 -d > "$D/workload.py" && '
        f'timeout -k 10 280 {python} "$D/workload.py" --mode {mode}'
    )
    result = target_executor.run(f"sh -c {shlex.quote(script)}", timeout=300)
    detail = workload_failure_detail(result, f"row_coherence_{mode}")
    output = f"{detail}\nstdout: {result.stdout[:2000]}\nstderr: {result.stderr[-2000:]}"
    assert result.ok, f"row_coherence_workload --mode {mode} failed (exit={result.exit_code}):{output}"
    # Some PyTorch builds exit 0 after an uncaught GPU error, so the result line is required too.
    lines = [line for line in result.stdout.splitlines() if line.startswith(_RESULT_PREFIX)]
    assert len(lines) == 1, f"row_coherence_workload --mode {mode} gave {len(lines)} result lines, expected 1:{output}"
    data = json.loads(lines[0][len(_RESULT_PREFIX) :])
    attach_text(json.dumps(data, indent=2), name=f"row_coherence_{mode}")
    if data["arch"] != arch:
        pytest.skip(f"default GEMM row coherence is only guaranteed on {arch}; the test ran on {data['arch']}")
    assert data["hipblaslt"], f"libhipblaslt was not loaded: {_stack(data)}"
    return data


def _stack(data: dict) -> str:
    """Describe the software and GPU that produced *data*."""
    return f"gpu={data['gpu']} ({data['arch']}) torch={data['torch']} hip={data['hip']} hipblaslt={data['hipblaslt']}"


def _assert_valid_output(measured: dict, precision: str, label: str) -> None:
    """Reject non-finite or plainly wrong output, which could otherwise look coherent."""
    limit = _MAX_REL_ERR[precision]
    assert measured["finite"], f"{label}: {precision} output has NaN or Inf"
    assert measured["rel_err"] <= limit, f"{label}: {precision} relative error {measured['rel_err']:.3e} > {limit:.0e}"


@pytest.mark.runtime.fast
@pytest.mark.parametrize("precision", ["fp32", "xf32"])
def test_identical_rows_coherence(
    row_coherence_arch: str,
    row_coherence_python: str,
    target_executor,
    precision: str,
):
    """torch.matmul returns one distinct row at every shape when all rows of A are identical."""
    data = _run_workload(target_executor, row_coherence_python, "rows", row_coherence_arch)
    cases = data["cases"]
    assert len(cases) == _NUM_SHAPES, f"expected {_NUM_SHAPES} shapes, got {len(cases)}; {_stack(data)}"

    split = []
    for case in cases:
        shape = "M={} K={} N={}".format(*case["shape"])
        label = f"{shape} [{_stack(data)}]"
        assert case["input_distinct"] == 1, f"{label}: test input rows are not identical"
        _assert_valid_output(case["fp64"], "fp64", label)
        assert case["fp64"]["distinct"] == 1, f"{label}: fp64 control has {case['fp64']['distinct']} distinct rows"
        _assert_valid_output(case[precision], precision, label)
        if precision == "xf32":
            assert case["xf32_differs_from_fp32"], f"{label}: allow_tf32 had no effect, xf32 was not tested"
        if case[precision]["distinct"] != 1:
            split.append(f"  {shape}: {case[precision]['distinct']} distinct output rows, expected 1")
    assert not split, f"{precision} GEMM output depends on the row position:\n" + "\n".join(split) + f"\n{_stack(data)}"


@pytest.mark.runtime.fast
def test_retrieval_top1_parity(
    row_coherence_arch: str,
    row_coherence_python: str,
    target_executor,
):
    """A two-tower retrieval model keeps Top-1 at 1.0 in fp32 and xf32 when candidates have exact copies."""
    data = _run_workload(target_executor, row_coherence_python, "top1", row_coherence_arch)
    label = f"two-tower retrieval [{_stack(data)}]"
    for precision in ("fp64", "fp32", "xf32"):
        _assert_valid_output(data[precision], precision, label)
    assert data["xf32_differs_from_fp32"], f"{label}: allow_tf32 had no effect, xf32 was not tested"
    control = data["fp64"]
    assert control["top1"] == 1.0, f"{label}: fp64 control Top-1 is not 1.0: {control}"
    assert control["max_distinct_per_group"] == 1, f"{label}: fp64 control is not coherent: {control}"

    # Each precision is checked against the known ranking. Comparing xf32 with fp32 alone
    # would miss a build in which both are wrong.
    broken = [
        f"  {precision}: Top-1={data[precision]['top1']:.4f} (expected 1.0), up to "
        f"{data[precision]['max_distinct_per_group']} distinct embeddings per item (expected 1)"
        for precision in ("fp32", "xf32")
        if data[precision]["top1"] != 1.0 or data[precision]["max_distinct_per_group"] != 1
    ]
    assert not broken, (
        f"{label}: exact copies of an item do not tie:\n"
        + "\n".join(broken)
        + f"\n  xf32 vs fp32 flips: {data['xf32_vs_fp32_flips']}"
    )

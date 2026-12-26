# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.compile NaN check on amd/ReasonLite-0.6B in the provisioned ROCm PyTorch environment.

transformers and einops are installed into the provisioned venv under a constraint that pins the installed
torch, so they cannot replace the ROCm wheel. The model is checked for NaN before compile. Three iterations
run torch.compile(fullgraph=True) at batch 2 and sequence 128.

Pass requires the script line "ALL TESTS PASSED - No NaN values detected!" and exit 0. NaN, a graph break,
or a model-download failure fails this case. Inf is a warning and the run still passes. A CPU fallback is an
error, because it would pass without using the GPU.
"""

from __future__ import annotations

import logging
import shlex

import pytest

from tests.common.ml_provisioning.workload import workload_failure_detail

logger = logging.getLogger(__name__)

_SCRIPT_TIMEOUT_S = 1800.0
_SUCCESS_LINE = "ALL TESTS PASSED - No NaN values detected!"


@pytest.mark.runtime.medium
@pytest.mark.gpu_vram(8)
def test_torch_compile_nan_check_wheel(
    nan_check_python: str,
    nan_check_script: str,
    target_executor,
    ld_path: dict,
) -> None:
    """torch.compile must not produce NaN on ReasonLite-0.6B.

    Runs the workload once under the provisioned interpreter with its defaults (batch 2, sequence 128,
    3 iterations, fullgraph=True) and requires exit 0 plus the success line.
    """
    ld = shlex.quote(ld_path["LD_LIBRARY_PATH"])
    result = target_executor.run(
        f"env LD_LIBRARY_PATH={ld} {shlex.quote(nan_check_python)} {shlex.quote(nan_check_script)}",
        timeout=_SCRIPT_TIMEOUT_S,
    )
    # The workload logs through the logging module, so its verdict lines are on stderr.
    output = f"{result.stdout}\n{result.stderr}"
    tail = "\n".join(output.splitlines()[-80:])

    assert "Device: CPU" not in output, f"The NaN check ran on CPU, which cannot pass a GPU test:\n{tail}"
    if "WARNING (Inf detected)" in output:
        logger.warning("torch.compile produced Inf values on ReasonLite-0.6B; Inf is a warning only")

    passed = result.exit_code == 0 and _SUCCESS_LINE in output and "TESTS FAILED" not in output
    if result.exit_code == 1:
        verdict = "reported a product failure (NaN, graph break or model download)"
    elif result.exit_code == 0:
        verdict = "exited 0 without the success line"
    else:
        verdict = "did not complete"
    detail = workload_failure_detail(result, "torch_compile_nan_check")
    assert passed, f"torch.compile NaN check {verdict} (exit={result.exit_code}){detail}\n{tail}"

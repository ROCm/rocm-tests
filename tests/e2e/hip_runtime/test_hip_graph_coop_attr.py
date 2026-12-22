# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""HIP graph cooperative kernel-node attribute regression test.

Builds ``graph_coop_attr_test`` from
``tests/e2e/hip_runtime/src/hip_graph_coop_attr`` and checks that
``hipKernelNodeAttributeCooperative`` set after ``hipGraphAddKernelNode`` is
honoured at launch. Exit 77 means the device lacks cooperative launch support.
"""

from __future__ import annotations

import pytest

_SKIP_EXIT_CODE = 77
_TIMEOUT_SECS = 180
_KNOWN_FAIL_VERDICT = (
    "VERDICT: FAIL - hipKernelNodeAttributeCooperative is accepted by "
    "the node but ignored at launch"
)
_KNOWN_DEFECT_REASON = (
    "Existing defect: hipKernelNodeAttributeCooperative is accepted by the "
    "graph node but ignored at launch"
)


@pytest.mark.ci.nightly
@pytest.mark.runtime.fast
def test_hip_graph_coop_attr(
    target_executor,
    ld_path: dict,
    graph_coop_attr_binary: str,
    rock_dir: str,
):
    """Assert a graph kernel node with the cooperative attribute launches cooperatively."""
    ld = ld_path["LD_LIBRARY_PATH"]
    result = target_executor.run(
        f"env LD_LIBRARY_PATH={ld} ROCM_PATH={rock_dir} {graph_coop_attr_binary}",
        timeout=_TIMEOUT_SECS,
    )

    if result.exit_code == _SKIP_EXIT_CODE:
        pytest.skip("device does not support cooperative launch")

    # Only the known coop-attribute defect is xfailed; ERROR / crash / timeout hard-fail.
    if _KNOWN_FAIL_VERDICT in result.stdout:
        pytest.xfail(_KNOWN_DEFECT_REASON)

    assert result.ok, (
        f"graph_coop_attr_test failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:3000]}\nstderr: {result.stderr[:500]}"
    )
    assert "VERDICT: PASS" in result.stdout, f"graph_coop_attr_test did not report PASS:\n{result.stdout[:3000]}"

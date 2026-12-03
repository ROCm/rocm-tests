# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Regression test for AISQA-9133 / ROCm#6126 — v_dot4_i32_i8 signed semantics.

On GFX11 (RDNA3), v_dot4_i32_i8 did not set neg_lo:[1,1,0] modifier, causing
negative int8 values to be treated as unsigned (512 instead of 0).

Fixed in ROCm 10.0.0.
"""

import pytest


@pytest.mark.ci.pr
@pytest.mark.ci.weekly
@pytest.mark.hw.gpu
@pytest.mark.layer.runtime
@pytest.mark.runtime.soak
@pytest.mark.parametrize("tc", ["tc01", "tc02", "tc03", "tc04", "tc05"])
def test_v_dot4_i32_i8_signed_semantics(tc: str, target_executor, v_dot4_binary):
    """Validate v_dot4_i32_i8 signed-semantics fix (all 5 test cases).

    TC-01: Customer reproducer — q=[1,-1,1,-1], k=[1,1,1,1] → expect 0
    TC-02: Signed INT8 edge-value matrix — 10 boundary vectors
    TC-03: Compiler vs inline-asm parity — bit-identical results
    TC-04: Alias vs explicit instruction — v_dot4_i32_i8 vs v_dot4_i32_iu8 neg_lo:[1,1,0]
    TC-05: Non-zero accumulator interaction — src2 with negative int8
    """
    result = target_executor.run(f"{v_dot4_binary} {tc}", timeout=60.0)

    assert result.ok, (
        f"v_dot4_i32_i8_signed_semantics {tc} failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert "PASS" in result.stdout and "PASS : 1" in result.stdout, (
        f"Expected 'PASS : 1' in {tc} output:\n{result.stdout}"
    )

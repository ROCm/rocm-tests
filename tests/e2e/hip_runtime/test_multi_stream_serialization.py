# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_multi_stream_serialization.py -- HIP multi-stream kernel serialization correctness.

Validates that AMD_SERIALIZE_KERNEL=1 (set internally by the binary via setenv)
correctly enforces serialized kernel dispatch across multiple HIP streams. Each
round: N streams submit M kernels concurrently; the serialization layer must
ensure correct ordering. Verifies device-side and host-side ordering invariants.

Regression guard for kernel scheduling correctness under AMD_SERIALIZE_KERNEL.

Binary compiled via CMake from:
    tests/e2e/hip_runtime/src/multi_stream_serialization.cpp

Runs at the binary's defaults (KS_STREAMS=4, KS_KERNELS=40, KS_ELEMENTS=262144,
KS_ROUNDS=900).
AMD_SERIALIZE_KERNEL=1 is set by the binary via setenv.

runtime.fast is declared explicitly.
"""

import pytest


@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_multi_stream_serialization(
    target_executor,
    binary_cmd,
    multi_stream_serialization_binary: str,
):
    """Validate HIP multi-stream serialization correctness (900 rounds of 4 x 40 kernels)."""
    # AMD_SERIALIZE_KERNEL is set internally by the binary via setenv().
    result = target_executor.run(
        binary_cmd(
            multi_stream_serialization_binary,
            env={"KS_STREAMS": "4", "KS_KERNELS": "40", "KS_ELEMENTS": "262144", "KS_ROUNDS": "900"},
        )
    )
    assert result.ok, (
        f"multi_stream_serialization failed (exit={result.exit_code}):\n"
        f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
    )
    assert "OVERALL: PASSED" in result.stdout, f"Expected 'OVERALL: PASSED' in stdout:\n{result.stdout[:2000]}"
    assert "OVERALL: FAILED" not in result.stdout, f"OVERALL: FAILED found in stdout:\n{result.stdout[:2000]}"
    assert "FAIL" not in result.stderr, f"Failure/error detected in stderr:\n{result.stderr[:1000]}"

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_miopen_np_nts_tensors.py -- MIOpen non-packed / non-trivially-strided tensor convolution.

Exercises MIOpen's 3-D convolution correctness when the input tensor uses
non-trivial (non-packed) strides.  The binary runs three convolution variants:

1. Non-packed buffer with non-packed descriptor (the target NP-NTS path).
2. Non-packed buffer with packed descriptor (intentional mismatch, for reference).
3. Packed buffer with packed descriptor (the ground-truth reference).

The binary prints "W00t!" when the NP-NTS convolution matches the packed
reference. The test passes when the output (stdout and stderr) has "W00t!" and
neither "this is BAD" nor "This is a BAD thing", and the binary exits 0.

Markers auto-injected by CATEGORY_PROFILES for tests/e2e/rocm_libs/:
    hw.gpu, layer.math_lib, ci.nightly, e2e.stack, os.linux

Explicit markers:
    runtime.medium
"""

import pytest

# The binary runs in seconds; a hang fails this test instead of holding the GPU.
_RUN_TIMEOUT = 10 * 60.0


@pytest.mark.os.both
@pytest.mark.runtime.medium
def test_miopen_np_nts_tensors(
    target_executor,
    binary_cmd,
    miopen_np_nts_tensors_binary: tuple[str | None, str],
):
    """Validate MIOpen correctness for non-packed, non-trivially-strided tensor convolution."""
    binary, build_error = miopen_np_nts_tensors_binary
    if binary is None:
        pytest.fail(f"miopen_np_nts_tensors build failed: {build_error}", pytrace=False)

    result = target_executor.run(binary_cmd(binary), timeout=_RUN_TIMEOUT)
    output = (result.stdout or "") + (result.stderr or "")
    detail = f"exit={result.exit_code}\n{output[:3000]}"

    assert "W00t!" in output, f"Expected 'W00t!' in the output:\n{detail}"
    assert "this is BAD" not in output, f"Output reports 'this is BAD':\n{detail}"
    assert "This is a BAD thing" not in output, f"Output reports 'This is a BAD thing':\n{detail}"
    assert result.exit_code == 0, f"Binary exited non-zero:\n{detail}"

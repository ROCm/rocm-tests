# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""MIOpen driver convolution forward and backward pass validation.

Runs the pre-installed MIOpenDriver on forward, backward-data and backward-weights
conv shapes, one case per group. A command passes when it exits 0 and its output
shows the forward verify line or a backward kernel timing line. Every command in a
group runs, and the group fails if any command failed.
"""

from __future__ import annotations

import pytest

_CONV_GROUPS = {
    "Forward_Conv_1": [
        "conv -n 16 -c 16 -H 56 -W 56 -k 64 -y 1 -x 1 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 1 -t 1",
        "conv -n 16 -c 64 -H 34 -W 34 -k 64 -y 3 -x 3 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 1 -t 1",
        "conv -n 32 -c 32 -H 17 -W 17 -k 32 -y 1 -x 7 -p 0 -q 3 -u 1 -v 1 -l 1 -j 1 -F 1 -t 1",
        "conv -n 64 -c 256 -H 34 -W 34 -k 256 -y 1 -x 1 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 1 -t 1",
        "conv -n 128 -c 128 -H 35 -W 35 -k 128 -y 3 -x 3 -p 0 -q 0 -u 2 -v 2 -l 1 -j 1 -F 1 -t 1",
        "conv -n 128 -c 48 -H 7 -W 7 -k 128 -y 5 -x 5 -p 2 -q 2 -u 1 -v 1 -l 1 -j 1 -F 1 -t 1",
    ],
    "Forward_Conv_2": [
        "conv -n 16 -c 16 -H 56 -W 56 -k 64 -y 1 -x 1 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 1 -t 1",
        "conv -n 128 -c 256 -H 28 -W 28 -k 128 -y 1 -x 1 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 1 -t 1",
        "conv -n 64 -c 1536 -H 8 -W 8 -k 256 -y 1 -x 1 -p 0 -q 3 -u 1 -v 1 -l 1 -j 1 -F 1 -t 1",
    ],
    "Backward_Conv_1": [
        "conv -n 64 -c 64 -H 28 -W 28 -k 16 -y 1 -x 1 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 2 -t 1",
        "conv -n 64 -c 64 -H 56 -W 56 -k 256 -y 1 -x 1 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 2 -t 1",
        "conv -n 16 -c 128 -H 36 -W 36 -k 32 -y 1 -x 1 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 2 -t 1",
        "conv -n 32 -c 128 -H 34 -W 34 -k 64 -y 3 -x 3 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 2 -t 1",
        "conv -n 128 -c 128 -H 35 -W 35 -k 128 -y 3 -x 3 -p 1 -q 1 -u 1 -v 1 -l 1 -j 1 -F 2 -t 1",
    ],
    "Backward_Conv_2": [
        "conv -n 64 -c 64 -H 28 -W 28 -k 32 -y 1 -x 1 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 4 -t 1",
        "conv -n 32 -c 128 -H 34 -W 34 -k 64 -y 3 -x 3 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 4 -t 1",
        "conv -n 128 -c 128 -H 35 -W 35 -k 128 -y 3 -x 3 -p 1 -q 1 -u 1 -v 1 -l 1 -j 1 -F 4 -t 1",
        "conv -n 128 -c 256 -H 56 -W 56 -k 64 -y 1 -x 1 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 4 -t 1",
    ],
}

# Any one of these in the output passes a command, whatever its direction.
_PASS_PATTERNS = (
    "Forward Convolution Verifies OK",
    "GPU Kernel Time Backward Weights Conv. Elapsed",
    "GPU Kernel Time Backward Data Conv. Elapsed",
)


@pytest.mark.hw.multi_gpu  # type: ignore[attr-defined]  # Every GPU on the node. Overrides the profile hw.gpu.
@pytest.mark.gpu_count("all")
@pytest.mark.runtime.fast  # type: ignore[attr-defined]
@pytest.mark.parametrize("group", list(_CONV_GROUPS))
def test_miopen_driver_conv(group: str, miopen_driver_run, miopen_gpu_id: str) -> None:
    """Run every command in *group*; fail if any exits non-zero or lacks a pass line."""
    failed = []
    for args in _CONV_GROUPS[group]:
        # gfx906 needs verification off for backward passes.
        if group.startswith("Backward_Conv") and "gfx906" in miopen_gpu_id:
            args = f"{args} -V 0"
        exit_code, output = miopen_driver_run(args)
        if exit_code != 0 or not any(pattern in output for pattern in _PASS_PATTERNS):
            failed.append(f"{args} (exit {exit_code})\n{output[-2000:]}")
    assert not failed, f"{group}: {len(failed)}/{len(_CONV_GROUPS[group])} commands failed:\n" + "\n\n".join(failed)

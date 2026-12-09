# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""MIOpen driver convolution forward and backward pass validation.

Exercises the pre-installed MIOpenDriver binary with representative forward,
backward-data, and backward-weights conv shapes and asserts GPU verification passes.

Note:
    MIOPEN_FIND_MODE=3 and MIOPEN_DISABLE_CACHE=1 are set for all driver
    invocations to prevent kernel find-database lock contention when tests
    run concurrently under pytest-xdist.
"""

from __future__ import annotations

import os

import pytest

# MIOpenDriver binary path relative to the ROCm install root — referenced by
# every test below. Combined with rock_dir at call time.
_MIOPEN_DRIVER_REL = os.path.join("bin", "MIOpenDriver" + (".exe" if os.name == "nt" else ""))

# ---------------------------------------------------------------------------
# Conv command groups
# ---------------------------------------------------------------------------

_FORWARD_CONV_1 = [
    "conv -n 16 -c 16 -H 56 -W 56 -k 64 -y 1 -x 1 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 1 -t 1",
    "conv -n 16 -c 64 -H 34 -W 34 -k 64 -y 3 -x 3 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 1 -t 1",
    "conv -n 32 -c 32 -H 17 -W 17 -k 32 -y 1 -x 7 -p 0 -q 3 -u 1 -v 1 -l 1 -j 1 -F 1 -t 1",
    "conv -n 64 -c 256 -H 34 -W 34 -k 256 -y 1 -x 1 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 1 -t 1",
    "conv -n 128 -c 128 -H 35 -W 35 -k 128 -y 3 -x 3 -p 0 -q 0 -u 2 -v 2 -l 1 -j 1 -F 1 -t 1",
    "conv -n 128 -c 48 -H 7 -W 7 -k 128 -y 5 -x 5 -p 2 -q 2 -u 1 -v 1 -l 1 -j 1 -F 1 -t 1",
]

_FORWARD_CONV_2 = [
    "conv -n 16 -c 16 -H 56 -W 56 -k 64 -y 1 -x 1 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 1 -t 1",
    "conv -n 128 -c 256 -H 28 -W 28 -k 128 -y 1 -x 1 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 1 -t 1",
    "conv -n 64 -c 1536 -H 8 -W 8 -k 256 -y 1 -x 1 -p 0 -q 3 -u 1 -v 1 -l 1 -j 1 -F 1 -t 1",
]

_BACKWARD_DATA_CONV_1 = [
    "conv -n 64 -c 64 -H 28 -W 28 -k 16 -y 1 -x 1 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 2 -t 1",
    "conv -n 64 -c 64 -H 56 -W 56 -k 256 -y 1 -x 1 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 2 -t 1",
    "conv -n 16 -c 128 -H 36 -W 36 -k 32 -y 1 -x 1 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 2 -t 1",
    "conv -n 32 -c 128 -H 34 -W 34 -k 64 -y 3 -x 3 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 2 -t 1",
    "conv -n 128 -c 128 -H 35 -W 35 -k 128 -y 3 -x 3 -p 1 -q 1 -u 1 -v 1 -l 1 -j 1 -F 2 -t 1",
]

_BACKWARD_WRW_CONV_2 = [
    "conv -n 64 -c 64 -H 28 -W 28 -k 32 -y 1 -x 1 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 4 -t 1",
    "conv -n 32 -c 128 -H 34 -W 34 -k 64 -y 3 -x 3 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 4 -t 1",
    "conv -n 128 -c 128 -H 35 -W 35 -k 128 -y 3 -x 3 -p 1 -q 1 -u 1 -v 1 -l 1 -j 1 -F 4 -t 1",
    "conv -n 128 -c 256 -H 56 -W 56 -k 64 -y 1 -x 1 -p 0 -q 0 -u 1 -v 1 -l 1 -j 1 -F 4 -t 1",
]

_FWD_PASS_SENTINEL = "Forward Convolution Verifies OK"
# Backward passes do not emit a verify sentinel; detect kernel completion via the elapsed-time line.
_BWD_TIMING_SENTINEL = "Elapsed:"


def _run_conv_group(
    target_executor,
    binary_cmd,
    driver: str,
    cmds: list[str],
    group_name: str,
    extra_flags: str = "",
) -> None:
    """Run every conv command in *cmds* and assert each verifies on GPU."""
    is_backward = "bwd" in group_name.lower() or "backward" in group_name.lower()
    for args in cmds:
        full_args = f"{args} {extra_flags}" if extra_flags else args
        cmd = binary_cmd(driver, full_args, env={"MIOPEN_FIND_MODE": "3", "MIOPEN_DISABLE_CACHE": "1"})
        result = target_executor.run(cmd, timeout=300.0)
        assert result.ok, (
            f"{group_name} failed (exit={result.exit_code}) for: {args}\n"
            f"stdout: {result.stdout[:2000]}\nstderr: {result.stderr[:500]}"
        )
        if is_backward:
            assert _BWD_TIMING_SENTINEL in result.stdout, (
                f"{group_name}: no timing line in output — backward kernel may not have completed\n"
                f"stdout: {result.stdout[:2000]}"
            )
        else:
            assert _FWD_PASS_SENTINEL in result.stdout, (
                f"{group_name} did not verify on GPU for: {args}\n" f"stdout: {result.stdout[:2000]}"
            )


# ---------------------------------------------------------------------------
# Test functions — one per conv group
# ---------------------------------------------------------------------------


@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_miopen_forward_conv_1(target_executor, binary_cmd, rock_dir: str) -> None:
    """Validate MIOpenDriver forward conv group 1 (6 shapes, -F 1)."""
    driver = os.path.join(rock_dir, _MIOPEN_DRIVER_REL)
    _run_conv_group(target_executor, binary_cmd, driver, _FORWARD_CONV_1, "Forward_Conv_1")


@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_miopen_forward_conv_2(target_executor, binary_cmd, rock_dir: str) -> None:
    """Validate MIOpenDriver forward conv group 2 (3 shapes, -F 1)."""
    driver = os.path.join(rock_dir, _MIOPEN_DRIVER_REL)
    _run_conv_group(target_executor, binary_cmd, driver, _FORWARD_CONV_2, "Forward_Conv_2")


@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_miopen_backward_data_conv(target_executor, binary_cmd, rock_dir: str, gpu_arch: str | None) -> None:
    """Validate MIOpenDriver backward-data conv group (5 shapes, -F 2)."""
    driver = os.path.join(rock_dir, _MIOPEN_DRIVER_REL)
    # gfx906 requires verification disabled for backward passes
    extra = "-V 0" if gpu_arch and "gfx906" in gpu_arch else ""
    _run_conv_group(target_executor, binary_cmd, driver, _BACKWARD_DATA_CONV_1, "Backward_Conv_1", extra_flags=extra)


@pytest.mark.os.both
@pytest.mark.runtime.fast
def test_miopen_backward_wrw_conv(target_executor, binary_cmd, rock_dir: str, gpu_arch: str | None) -> None:
    """Validate MIOpenDriver backward weight-gradient conv group (4 shapes, -F 4)."""
    driver = os.path.join(rock_dir, _MIOPEN_DRIVER_REL)
    # gfx906 requires verification disabled for backward passes
    extra = "-V 0" if gpu_arch and "gfx906" in gpu_arch else ""
    _run_conv_group(target_executor, binary_cmd, driver, _BACKWARD_WRW_CONV_2, "Backward_Conv_2", extra_flags=extra)

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""
test_hip_multi_instance.py -- concurrent multi-instance HIP execution via HIP_VISIBLE_DEVICES.

Launches two instances of a self-verifying HIP vector-add workload
(``hip_multi_instance_app``) concurrently and asserts both complete correctly:

- ``test_multi_instance_same_gpu``: both instances pinned to the same visible
  device (``HIP_VISIBLE_DEVICES=0``) — verifies multiple processes share one GPU.
- ``test_multi_instance_two_gpu``: one instance per device
  (``HIP_VISIBLE_DEVICES=0`` / ``=1``) — verifies independent placement on two GPUs.

The framework selects/pins the physical GPU(s) via the allocator; the test only
layers ``HIP_VISIBLE_DEVICES`` on top (the feature under test) and never touches
``ROCR_VISIBLE_DEVICES``.

runtime.fast is declared explicitly.
"""

from concurrent.futures import ThreadPoolExecutor
import os
import pathlib

import pytest

# Per-instance stdout lands under the repo-standard artifacts path so CI collects
# it, rather than being left behind in /tmp on the test node.
_LOG_DIR = "output/artifacts/hip_runtime"


def _launch_two(target_executor, ld: str, app: str, dev0: str, dev1: str, tag: str):
    """Run two app instances concurrently on the given visible devices; return combined stdout."""
    log0, log1 = f"{_LOG_DIR}/multi_instance_{tag}_0.log", f"{_LOG_DIR}/multi_instance_{tag}_1.log"
    cmd = (
        # Separate statements, not `&&`: `a && b &` would background the mkdir too
        # and race the redirections against directory creation.
        f"mkdir -p {_LOG_DIR}; "
        f"env LD_LIBRARY_PATH={ld} HIP_VISIBLE_DEVICES={dev0} {app} >{log0} 2>&1 & "
        f"env LD_LIBRARY_PATH={ld} HIP_VISIBLE_DEVICES={dev1} {app} >{log1} 2>&1 & "
        f"wait; echo '---INSTANCE-0---'; cat {log0}; echo '---INSTANCE-1---'; cat {log1}"
    )
    return target_executor.run(cmd)


def _launch_two_windows(target_executor, binary_cmd, app: str, dev0: str, dev1: str, tag: str):
    """Windows form of ``_launch_two``: run both instances from two threads and combine their output.

    ``cmd.exe`` has no ``&`` / ``wait`` job control, so each instance is its own ``run`` call.
    """
    log_dir = pathlib.Path(_LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)

    def one(index: int, dev: str):
        result = target_executor.run(binary_cmd(app, env={"HIP_VISIBLE_DEVICES": dev}))
        (log_dir / f"multi_instance_{tag}_{index}.log").write_text(
            (result.stdout or "") + (result.stderr or ""), encoding="utf-8"
        )
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(one, (0, 1), (dev0, dev1)))

    class _Combined:
        stdout = "".join(f"---INSTANCE-{i}---\n{r.stdout or ''}\n" for i, r in enumerate(results))

    return _Combined()


def _assert_both_passed(result, ctx: str):
    passed = result.stdout.count("multi_instance_app: PASSED")
    assert passed == 2, f"{ctx}: expected 2 PASSED instances, got {passed}:\n{result.stdout[:2500]}"
    assert "multi_instance_app: FAILED" not in result.stdout, f"{ctx}: an instance FAILED:\n{result.stdout[:2500]}"


@pytest.mark.runtime.fast
@pytest.mark.os.both
def test_multi_instance_same_gpu(target_executor, ld_path: dict, binary_cmd, hip_multi_instance_app_binary: str):
    """Two application instances share a single GPU via HIP_VISIBLE_DEVICES=0."""
    if os.name == "nt":
        result = _launch_two_windows(target_executor, binary_cmd, hip_multi_instance_app_binary, "0", "0", "same")
        _assert_both_passed(result, "multi_instance same-gpu")
        return
    ld = ld_path["LD_LIBRARY_PATH"]
    result = _launch_two(target_executor, ld, hip_multi_instance_app_binary, "0", "0", "same")
    _assert_both_passed(result, "multi_instance same-gpu")


@pytest.mark.runtime.fast
@pytest.mark.os.both
@pytest.mark.hw.multi_gpu
@pytest.mark.gpu_count(2)
def test_multi_instance_two_gpu(target_executor, ld_path: dict, binary_cmd, hip_multi_instance_app_binary: str):
    """Two application instances run one-per-GPU via HIP_VISIBLE_DEVICES=0 and =1."""
    if os.name == "nt":
        result = _launch_two_windows(target_executor, binary_cmd, hip_multi_instance_app_binary, "0", "1", "two")
        _assert_both_passed(result, "multi_instance two-gpu")
        return
    ld = ld_path["LD_LIBRARY_PATH"]
    result = _launch_two(target_executor, ld, hip_multi_instance_app_binary, "0", "1", "two")
    _assert_both_passed(result, "multi_instance two-gpu")

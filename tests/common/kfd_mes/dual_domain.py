# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run shapes and report verification for the DPX dual-domain isolation binary."""

from __future__ import annotations

from dataclasses import dataclass
import re
import shlex

from tests.common.kfd_mes.constants import QUALIFY_DURATION_SEC, QUALIFY_TIMEOUT_SECS
from tests.common.kfd_mes.steps import KfdMesSpec, privilege_prefix, run_logged_binary

# A DPX split exposes two compute nodes (partitions) per physical GPU.
PARTITIONS_PER_GPU = 2
SHORT_DURATION_SEC = 60
SHORT_TIMEOUT_SECS = 900.0
ARTIFACTS = ("summary.txt", "topology_before.txt", "topology_after.txt", "dmesg_delta.txt")

# The MES firmware trace is either absent from the driver build, or present and fully passing.
_MES_TRACE_ABSENT = "MES firmware trace file is absent from this driver build"
_MES_TRACE_ROWS = (
    "MES firmware trace is readable",
    "MES firmware trace has scheduling records",
    "MES firmware trace has no scheduler failure",
)


@dataclass(frozen=True)
class DualDomainShape:
    """Run length and limits of one dual-domain run."""

    duration_sec: int
    timeout: float
    allow_skip: bool


SHORT_SHAPE = DualDomainShape(SHORT_DURATION_SEC, SHORT_TIMEOUT_SECS, allow_skip=True)
# A qualification run must fail, not skip, once the gate has passed.
QUALIFY_SHAPE = DualDomainShape(QUALIFY_DURATION_SEC, QUALIFY_TIMEOUT_SECS, allow_skip=False)


def _row_passed(report: str, name: str) -> bool:
    """True when the report has a ``[PASS] <name>:`` row."""
    return re.search(rf"^\[PASS\] {re.escape(name)}:", report, re.MULTILINE) is not None


def run_dual_domain_step(
    target_executor,
    rock_dir: str,
    ld_path: dict,
    binary: str,
    spec: KfdMesSpec,
    gpu_count: int,
    shape: DualDomainShape,
) -> None:
    """Run the binary on ``gpu_count`` physical GPUs and require every documented row to pass.

    The CU expectation is derived by the binary from the KFD topology (96 or 128 per node) and
    checked against the supported board values. A missing topology skips a short run and fails a qualification run.
    """
    sudo = privilege_prefix(target_executor)
    node_count = gpu_count * PARTITIONS_PER_GPU
    artifacts = list(ARTIFACTS)
    for node in range(node_count):
        artifacts += [f"gpu{node}.log", f"gpu{node}.result"]
    run = run_logged_binary(
        target_executor,
        ld_path,
        binary,
        f"--gpu-count {gpu_count} --duration-sec {shape.duration_sec}",
        sudo=sudo,
        artifacts=artifacts,
        timeout=shape.timeout,
        # amd-smi is resolved through PATH inside the binary, so put the ROCm bin directory first.
        env_prefix=f"PATH={shlex.quote(f'{rock_dir}/bin')}:$PATH ",
        allow_skip=shape.allow_skip,
        label=spec.name,
    )
    stdout = run.result.stdout
    assert "RESULT: PASS" in stdout, f"no overall PASS in output:\n{stdout[-3000:]}"
    assert not re.search(r"^\[FAIL\]", stdout, re.MULTILINE), f"report contains a failed row:\n{stdout[-3000:]}"
    summary = run.artifacts["summary.txt"]
    assert summary, "summary.txt was not produced"
    assert "RESULT: PASS" in summary, f"summary.txt is not a pass:\n{summary[-1500:]}"

    required = list(spec.required_checks) + [f"Partition {node} dispatch completed" for node in range(node_count)]
    missing = [name for name in required if not _row_passed(stdout, name)]
    assert not missing, f"required rows missing or not passing: {missing}\n{stdout[-3000:]}"
    cu_rows = len(re.findall(r"^\[PASS\] CU count on KFD node \d+:", stdout, re.MULTILINE))
    assert cu_rows >= node_count, f"expected a passing CU row for each of {node_count} nodes, found {cu_rows}"
    trace_ok = _row_passed(stdout, _MES_TRACE_ABSENT) or all(_row_passed(stdout, name) for name in _MES_TRACE_ROWS)
    assert trace_ok, f"MES firmware trace rows missing or not passing:\n{stdout[-3000:]}"

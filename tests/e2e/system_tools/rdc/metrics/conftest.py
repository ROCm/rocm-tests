# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""conftest.py -- Fixtures for tests/e2e/system_tools/rdc/metrics/.

No binaries are built: the tests use rdcd, rdci, amd-smi and rocblas-bench from
the ROCm under test. ``rdc_node`` skips when the node cannot run them, including
when an rdcd is already running. Only one can run per node, and an existing one
may be monitoring the node for someone else, so it is left alone.
"""

from __future__ import annotations

import json
import shlex

import pytest

from framework.reporting.allure_reporter import attach_text
from tests.e2e.system_tools.amd_smi._amdsmi_cli import gpu_records, run_amd_smi, smi_target
from tests.e2e.system_tools.rdc.metrics._rdc_node import RDCD_PORT, Gpu, RdcNode

_PROBE_TIMEOUT = 60.0
# Architectures where RDC must report SIMD utilization; elsewhere it is checked if reported.
_SIMD_REQUIRED_ARCHS = frozenset({"gfx950"})


def _resolve(executor, rock_dir: str, name: str) -> str:
    """Return *name* from ``<rock_dir>/bin``, else from PATH; skip when absent."""
    candidate = f"{rock_dir.rstrip('/')}/bin/{name}"
    if executor.run(f"test -x {shlex.quote(candidate)}", timeout=_PROBE_TIMEOUT).ok:
        return candidate
    found = executor.run(f"command -v {shlex.quote(name)}", timeout=_PROBE_TIMEOUT)
    path = (found.stdout or "").strip()
    if not found.ok or not path:
        pytest.skip(f"{name} is not installed under {rock_dir} or on PATH")
    return path


def _list_gpus(executor, amd_smi: str, ld_path: dict) -> list[Gpu]:
    records = gpu_records(json.loads(run_amd_smi(executor, amd_smi, ld_path, "list -e --json")))
    if any(record.get("partition_id", 0) != 0 for record in records):
        pytest.skip("GPUs are partitioned; these tests compare whole GPUs")
    return [
        Gpu(
            index=int(record["gpu"]),
            bdf=str(record["bdf"]),
            hip_id=int(record["hip_id"]),
            node_id=int(record["node_id"]),
            oam_id=str(record.get("oam_id", "N/A")),
        )
        for record in records
    ]


@pytest.fixture
def rdc_node(target_executor, rock_dir: str, ld_path: dict, request) -> RdcNode:
    """RDC, amd-smi and the GEMM load on the node under test, with no rdcd running yet."""
    rdcd = _resolve(target_executor, rock_dir, "rdcd")
    rdci = _resolve(target_executor, rock_dir, "rdci")
    rocblas_bench = _resolve(target_executor, rock_dir, "rocblas-bench")
    amd_smi = shlex.quote(_resolve(target_executor, rock_dir, "amd-smi"))

    if not target_executor.run("sudo -n true", timeout=_PROBE_TIMEOUT).ok:
        pytest.skip("rdcd needs root to read profiler counters, and passwordless sudo is not available")
    in_use = f"pgrep -x rdcd || ss -ltn | grep ':{RDCD_PORT} '"
    if target_executor.run(in_use, timeout=_PROBE_TIMEOUT).ok:
        pytest.skip(f"an rdcd is already running, or port {RDCD_PORT} is in use; leaving it alone")

    arch = smi_target(target_executor, amd_smi, rock_dir, ld_path).arch
    node = RdcNode(
        executor=target_executor,
        rdcd=rdcd,
        rdci=rdci,
        rocblas_bench=rocblas_bench,
        amd_smi=amd_smi,
        ld_path=ld_path,
        gpus=_list_gpus(target_executor, amd_smi, ld_path),
        simd_required=arch in _SIMD_REQUIRED_ARCHS,
        log_prefix=f"output/artifacts/executor-logs/{request.node.name}",
    )
    # One idle GPU has nothing to be compared with.
    if len(node.idle_gpus()) < 2:
        pytest.skip(f"needs at least 2 idle GPUs; activity per GPU: {node.activity()}")

    yield node

    attach_text("\n".join(["timestamp,gpu,active_cycles,simd,amd_smi_busy", *node.history]), name="RDC samples")

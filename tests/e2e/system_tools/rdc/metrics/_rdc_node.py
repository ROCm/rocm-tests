# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Run rdcd, load one GPU, and sample RDC next to amd-smi on the target node.

RDC, HIP and the kernel each number GPUs in their own order. ``amd-smi list -e``
gives every numbering for one device, and the load is only trusted once amd-smi
shows the intended GPU busy.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json
import logging
import shlex
import time
from typing import Any

import pytest

from tests.e2e.system_tools.amd_smi._amdsmi_cli import gpu_records, run_amd_smi
from tests.e2e.system_tools.rdc.metrics._attribution import (
    TIMESTAMP_FORMAT,
    Disagreement,
    Sample,
    StreakTracker,
    check_sample,
    parse_dmon,
)

logger = logging.getLogger(__name__)

RDCD_PORT = 50051
_FIELDS = "RDC_FI_PROF_ACTIVE_CYCLES,RDC_FI_PROF_SIMD_UTILIZATION"

_PROBE_TIMEOUT = 60.0
_RDCD_START_SECS = 60
_RDCD_STOP_SECS = 30
_LOAD_START_SECS = 120.0
_LOAD_STOP_SECS = 60.0
_REFRESH_TIMEOUT_SECS = 90.0
# Rows per rdci call, printed once a second.
_DMON_ROWS = 6
# A refresh stamped just after a load change can still cover time before it.
_SETTLE = timedelta(seconds=2)

# amd-smi GFX activity (%). Anything between the two is not judged.
SMI_BUSY_MIN = 50.0
SMI_IDLE_MAX = 10.0

_GEMM_SIZE = 16384
# Far more iterations than any run needs; the load is stopped, not awaited.
_GEMM_ITERS = 100_000_000


@dataclass(frozen=True)
class Gpu:
    """One physical GPU and its number in each enumeration."""

    index: int  # amd-smi and RDC
    bdf: str
    hip_id: int
    node_id: int  # kernel (KFD) order
    oam_id: str

    def __str__(self) -> str:
        """Identify the GPU in logs and failure messages."""
        return f"GPU {self.index} (BDF {self.bdf}, OAM {self.oam_id})"


@dataclass(frozen=True)
class Window:
    """RDC samples and what amd-smi showed while they were taken.

    ``busy`` is True or False when every amd-smi reading agreed, else None.
    """

    samples: list[Sample]
    busy: dict[int, bool | None]

    def latest(self) -> dict[int, datetime]:
        """Timestamp of the newest sample of each GPU."""
        return {sample.gpu: sample.timestamp for sample in self.samples}


def _all_agree(readings: list[float]) -> bool | None:
    if min(readings) >= SMI_BUSY_MIN:
        return True
    if max(readings) <= SMI_IDLE_MAX:
        return False
    return None


@dataclass
class RdcNode:
    """RDC, amd-smi and the GEMM load on the node under test."""

    executor: Any
    rdcd: str
    rdci: str
    rocblas_bench: str
    amd_smi: str
    ld_path: dict
    gpus: list[Gpu]
    simd_required: bool
    log_prefix: str
    history: list[str] = field(default_factory=list)

    @property
    def indices(self) -> list[int]:
        """RDC index of every GPU, in RDC's default order."""
        return [gpu.index for gpu in self.gpus]

    @property
    def kernel_first(self) -> Gpu:
        """The GPU the kernel enumerates first."""
        return min(self.gpus, key=lambda gpu: gpu.node_id)

    def gpu(self, index: int) -> Gpu:
        """Return the GPU with RDC index *index*."""
        return next(gpu for gpu in self.gpus if gpu.index == index)

    def now(self) -> datetime:
        """Node-local time, comparable with the timestamps ``rdci`` prints."""
        result = self.executor.run("LC_ALL=C date '+%a %b %d %H:%M:%S %Y'", timeout=_PROBE_TIMEOUT)
        return datetime.strptime(result.stdout.strip(), TIMESTAMP_FORMAT)

    def activity(self) -> dict[int, float]:
        """amd-smi GFX activity of every GPU, in percent."""
        doc = json.loads(run_amd_smi(self.executor, self.amd_smi, self.ld_path, "metric --usage --json"))
        activity = {}
        for record in gpu_records(doc):
            value = record["usage"]["gfx_activity"]
            if not isinstance(value, dict):
                pytest.fail(f"amd-smi reports no GFX activity for GPU {record['gpu']}: {value!r}")
            activity[int(record["gpu"])] = float(value["value"])
        return activity

    def idle_gpus(self) -> list[Gpu]:
        """GPUs amd-smi currently shows idle."""
        activity = self.activity()
        return [gpu for gpu in self.gpus if activity[gpu.index] <= SMI_IDLE_MAX]

    # ------------------------------------------------------------------
    # rdcd
    # ------------------------------------------------------------------

    @contextmanager
    def daemon(self) -> Iterator[None]:
        """Run a fresh unauthenticated ``rdcd``, and stop that same process afterwards.

        rdcd runs as root, so the background handle cannot signal it. It records
        its own PID and is stopped by that PID; matching by name could stop an
        rdcd that belongs to someone else.
        """
        # A private directory: root may not write to another user's file directly in /tmp.
        pid_dir = self.executor.run("mktemp -d", timeout=_PROBE_TIMEOUT).stdout.strip()
        pid_file = f"{pid_dir}/rdcd.pid"
        library_path = shlex.quote(self.ld_path["LD_LIBRARY_PATH"])
        # rdcd has to see every GPU, whatever the executor made visible to HIP.
        # It runs as root without authentication, so it only listens on loopback.
        script = (
            f"echo $$ > {pid_file}; "
            f"exec env -u ROCR_VISIBLE_DEVICES LD_LIBRARY_PATH={library_path} "
            f"{shlex.quote(self.rdcd)} -u -a 127.0.0.1"
        )
        process = self.executor.start_background(
            f"exec sudo -n sh -c {shlex.quote(script)}",
            log_path=f"{self.log_prefix}__rdcd.log",
            console_label="rdcd",
        )
        try:
            ready = self.executor.run(
                f"timeout {_RDCD_START_SECS} sh -c " f"'until ss -ltn | grep -q \":{RDCD_PORT} \"; do sleep 0.5; done'",
                timeout=_RDCD_START_SECS + 30.0,
            )
            if not ready.ok or not process.is_alive:
                pytest.fail(f"rdcd did not start listening on port {RDCD_PORT}; see {self.log_prefix}__rdcd.log")
            yield
        finally:
            stopped = self.executor.run(
                f"pid=$(cat {pid_file}); sudo -n kill $pid 2>/dev/null; "
                f'timeout {_RDCD_STOP_SECS} sh -c "while sudo -n kill -0 $pid 2>/dev/null; do sleep 0.5; done" '
                f"|| sudo -n kill -9 $pid; sudo -n rm -rf {pid_dir}",
                timeout=_RDCD_STOP_SECS + 30.0,
            )
            if not stopped.ok:
                logger.warning("Stopping rdcd returned %s: %s", stopped.exit_code, stopped.stderr)
            process.stop(timeout=10.0)

    def _dmon(self, gpus: Sequence[int]) -> list[Sample]:
        library_path = shlex.quote(self.ld_path["LD_LIBRARY_PATH"])
        result = self.executor.run(
            f"env LD_LIBRARY_PATH={library_path} {shlex.quote(self.rdci)} dmon -u -t "
            f"-i {','.join(map(str, gpus))} -e {_FIELDS} -c {_DMON_ROWS} -d 1000",
            timeout=_PROBE_TIMEOUT,
        )
        output = (result.stdout or "") + (result.stderr or "")
        assert result.ok, f"rdci dmon failed (exit={result.exit_code}):\n{output[-2000:]}"
        return parse_dmon(result.stdout or "")

    def sample(self, gpus: Sequence[int], *, after: datetime | dict[int, datetime], refreshes: int = 1) -> Window:
        """Collect *refreshes* new RDC values per GPU, all stamped later than *after*.

        *gpus* are queried in the order given. RDC keeps returning its last value
        until the next refresh, so older values are dropped. Pass a dict to give
        each GPU its own *after*.
        """
        since = after if isinstance(after, dict) else dict.fromkeys(gpus, after)
        found: dict[tuple[int, datetime], Sample] = {}
        readings = [self.activity()]
        deadline = time.monotonic() + _REFRESH_TIMEOUT_SECS
        while True:
            for sample in self._dmon(gpus):
                if sample.timestamp > since[sample.gpu]:
                    found[(sample.gpu, sample.timestamp)] = sample
            readings.append(self.activity())
            counts = {gpu: sum(1 for key in found if key[0] == gpu) for gpu in gpus}
            if min(counts.values()) >= refreshes:
                break
            if time.monotonic() > deadline:
                pytest.fail(
                    f"RDC did not return {refreshes} new value(s) for every GPU within "
                    f"{_REFRESH_TIMEOUT_SECS:.0f} s; new values per GPU: {counts}"
                )

        busy = {gpu: _all_agree([reading[gpu] for reading in readings]) for gpu in gpus}
        samples = sorted(found.values(), key=lambda s: (s.timestamp, s.gpu))
        for s in samples:
            self.history.append(f"{s.timestamp.isoformat()},{s.gpu},{s.cycles:.0f},{s.simd},{busy[s.gpu]}")
        return Window(samples, busy)

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    @contextmanager
    def load(self, gpu: Gpu, max_secs: int) -> Iterator[datetime]:
        """Keep *gpu* busy with one long GEMM; yield the time from which samples count.

        *max_secs* ends the GEMM even if this process dies before stopping it.
        """
        library_path = shlex.quote(self.ld_path["LD_LIBRARY_PATH"])
        size = _GEMM_SIZE
        log_path = f"{self.log_prefix}__gemm_gpu{gpu.index}.log"
        # exec: stopping the handle signals only the process it started.
        process = self.executor.start_background(
            f"exec timeout -k 10 {max_secs} env LD_LIBRARY_PATH={library_path} {shlex.quote(self.rocblas_bench)} "
            f"-f gemm -r f16_r -m {size} -n {size} -k {size} --device {gpu.hip_id} --iters {_GEMM_ITERS}",
            log_path=log_path,
            console_label=f"gemm-gpu{gpu.index}",
        )
        try:
            deadline = time.monotonic() + _LOAD_START_SECS
            while (activity := self.activity())[gpu.index] < SMI_BUSY_MIN:
                if not process.is_alive:
                    pytest.fail(f"rocblas-bench exited before {gpu} became busy; see {log_path}")
                if time.monotonic() > deadline:
                    pytest.fail(f"{gpu} did not become busy in amd-smi; activity per GPU: {activity}")
                time.sleep(1.0)
            yield self.now() + _SETTLE
            if not process.is_alive:
                pytest.fail(f"rocblas-bench on {gpu} exited before it was stopped; see {log_path}")
        finally:
            process.stop(timeout=15.0)
            self._await_idle(gpu)

    def _await_idle(self, gpu: Gpu) -> None:
        deadline = time.monotonic() + _LOAD_STOP_SECS
        while self.activity()[gpu.index] > SMI_IDLE_MAX:
            if time.monotonic() > deadline:
                logger.warning("%s is still busy %.0f s after its load was stopped", gpu, _LOAD_STOP_SECS)
                return
            time.sleep(1.0)

    # ------------------------------------------------------------------
    # Verdict
    # ------------------------------------------------------------------

    def judge(
        self,
        window: Window,
        baselines: dict[int, float],
        tracker: StreakTracker,
        loaded: Gpu | None = None,
    ) -> list[Disagreement]:
        """Compare *window* with amd-smi; return GPUs whose streak reached the limit.

        *loaded* is the GPU this test put a load on. Other busy GPUs run someone
        else's job, so only their active cycles are compared.

        A GPU is not judged when amd-smi was unclear about it, or did not show
        *loaded* busy: there is nothing reliable to compare RDC with.
        """
        unclear = {gpu for gpu, busy in window.busy.items() if busy is None}
        if loaded is not None and not window.busy[loaded.index]:
            unclear.add(loaded.index)
        if unclear:
            logger.warning(
                "amd-smi activity was unclear, not judging: %s", ", ".join(str(self.gpu(i)) for i in unclear)
            )

        found = []
        for sample in window.samples:
            if sample.gpu in unclear:
                continue
            busy = bool(window.busy[sample.gpu])
            reason = check_sample(
                sample,
                busy=busy,
                baseline=baselines[sample.gpu],
                check_simd=not busy or (loaded is not None and sample.gpu == loaded.index),
                simd_required=self.simd_required,
            )
            disagreement = tracker.add(sample, reason)
            if disagreement:
                found.append(disagreement)
        return found

    def describe(self, disagreement: Disagreement, context: str) -> str:
        """One line naming when, which GPU and why."""
        sample = disagreement.sample
        return f"{sample.timestamp.isoformat()} {self.gpu(sample.gpu)}, {context}: {disagreement.reason}"

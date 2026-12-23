# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
node_pool.py -- Fleet manager: GPU topology discovery, slot acquisition, and release.

NodePool discovers GPUs at session start, maintains per-node GpuAllocator instances,
and provides file-locked slot acquisition (acquire_slot, acquire_slots,
acquire_multi_node). Used exclusively via target_executor — not called from tests.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import logging
import threading
import time

from framework.gpu.allocator import GpuAllocator
from framework.gpu.detector import AbstractGpuDetector, GpuInfo, _get_gpu_detector
from framework.markers.gpu_count import GPU_COUNT_ALL
from framework.nodes.gpu_file_lock import GpuFileLock
from framework.nodes.node_spec import NodeSpec
from framework.nodes.pending_tracker import PendingAcquisitionTracker

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# NodeSlot — atomic (node, gpu) resource unit
# ---------------------------------------------------------------------------


@dataclass
class NodeSlot:
    """Atomic resource: one (node, gpu) pair acquired from the pool.

    Returned by ``NodePool.acquire_slot()`` and ``acquire_slots()``.
    Call ``make_executor()`` to get a fully configured executor for this slot.

    Attributes:
        node_spec:  Descriptor for the hosting node.
        gpu_info:   GPU metadata (arch, VRAM, NUMA node).
        _file_lock: Active ``GpuFileLock`` held by this slot.
        _ssh:       ``SshExecutor`` for remote nodes; ``None`` for local.
    """

    node_spec: NodeSpec
    gpu_info: GpuInfo
    _file_lock: GpuFileLock
    _ssh: object | None = field(default=None, repr=False)  # SshExecutor | None

    @property
    def gpu_label(self) -> str:
        """Short label for this GPU, e.g. ``"GPU-0"``."""
        return f"GPU-{self.gpu_info.index}"

    def make_executor(
        self,
        test_id: str = "",
        log_path: str | None = None,
        session_log_path: str | None = None,
    ):
        """Return an executor with a ``TestLogger`` attached.

        LOCAL slot:  ``LocalExecutor(gpu_index=N, test_logger=TestLogger(...))``
        REMOTE slot: ``SshExecutor(gpu_indices=[N], test_logger=TestLogger(...))``

        ``TestLogger`` is opened here (``FileHandler`` created) and must be
        closed by the caller's ``finally`` block via ``executor.test_logger.close()``.

        Args:
            test_id:          Test function name.
            log_path:         Per-test log file (written fresh, mode ``"w"``).
            session_log_path: Session-wide aggregate log path (``open("a")`` per event).

        Returns:
            ``LocalExecutor`` or ``SshExecutor`` with ``test_logger`` set.
        """
        from framework.logging.test_logger import TestLogger  # pylint: disable=import-outside-toplevel

        tl = TestLogger(
            test_id=test_id,
            node_label=self.node_spec.label,
            gpu_label=self.gpu_label,
            log_path=log_path,
            session_log_path=session_log_path,
        )

        if self.node_spec.is_local:
            from framework.executors.local_executor import LocalExecutor  # pylint: disable=import-outside-toplevel

            return LocalExecutor(
                gpu_index=self.gpu_info.index,
                stream_stdout=True,
                stream_stderr=False,
                log_path=None,
                test_logger=tl,
            )

        from framework.executors.ssh_executor import (  # pylint: disable=import-outside-toplevel
            SshExecutor as _SshExecutor,
        )

        ssh: _SshExecutor = self._ssh  # type: ignore[assignment]
        ssh.gpu_indices = [self.gpu_info.index]
        ssh.test_logger = tl
        return ssh


@dataclass
class MultiGpuSlots:
    """Group of ``NodeSlot`` objects from the SAME node (intra-node multi-GPU).

    Returned by ``NodePool.acquire_slots()`` for
    ``@pytest.mark.hw.multi_gpu`` tests.

    Attributes:
        slots:      Ordered list of acquired slots (same node, different GPUs).
        node_spec:  The shared node descriptor.
    """

    slots: list[NodeSlot]
    node_spec: NodeSpec
    _log_path: str | None = field(default=None, repr=False)
    _session_log_path: str | None = field(default=None, repr=False)

    @property
    def gpu_indices(self) -> list[int]:
        """GPU ordinals in allocation order."""
        return [s.gpu_info.index for s in self.slots]

    @property
    def count(self) -> int:
        """Number of GPUs in this group."""
        return len(self.slots)

    def make_executor(
        self,
        test_id: str = "",
        log_path: str | None = None,
        session_log_path: str | None = None,
    ):
        """Return a ``LocalExecutor`` or ``SshExecutor`` with ``TestLogger`` attached and all GPUs visible.

        LOCAL: ``LocalExecutor(gpu_index=[0,1,...], stream_stdout=True, test_logger=...)``
        REMOTE: ``SshExecutor(ssh, gpu_indices=[0,1,...], test_logger=...)``

        The inner executor streams stdout live to the console. stderr is written
        verbatim via ``TestLogger`` block-header format.

        Log paths are resolved in priority order: explicit argument → fixture-injected
        attribute (``_log_path`` / ``_session_log_path``) → default (``None``).
        The fixture injects these so tests only need to pass ``test_id``.

        Args:
            test_id:          Test function name for the label prefix.
            log_path:         Per-test log file (write mode, created fresh).  Falls back to
                              ``self._log_path`` when ``None``.
            session_log_path: Session-wide aggregate log file (append mode per event).  Falls
                              back to ``self._session_log_path`` when ``None``.

        Returns:
            ``LocalExecutor`` or ``SshExecutor`` with ``test_logger`` attached (all GPUs visible).
        """
        from framework.logging.test_logger import TestLogger  # pylint: disable=import-outside-toplevel

        effective_log = log_path or getattr(self, "_log_path", None)
        effective_session_log = session_log_path or getattr(self, "_session_log_path", None)

        gpu_label = f"GPU-{','.join(str(i) for i in self.gpu_indices)}"
        tl = TestLogger(
            test_id=test_id,
            node_label=self.node_spec.label,
            gpu_label=gpu_label,
            log_path=effective_log,
            session_log_path=effective_session_log,
        )

        if self.node_spec.is_local:
            from framework.executors.local_executor import LocalExecutor  # pylint: disable=import-outside-toplevel

            return LocalExecutor(
                gpu_index=self.gpu_indices,  # list[int] → ROCR_VISIBLE_DEVICES=N,M,...
                stream_stdout=True,
                stream_stderr=False,
                log_path=None,
                test_logger=tl,
            )

        from framework.executors.ssh_executor import (  # pylint: disable=import-outside-toplevel
            SshExecutor as _SshExecutorMulti,
        )

        ssh_multi: _SshExecutorMulti = self.slots[0]._ssh  # type: ignore[assignment]
        ssh_multi.gpu_indices = self.gpu_indices
        ssh_multi.test_logger = tl
        return ssh_multi

    def make_unmasked_executor(
        self,
        test_id: str = "",
        log_path: str | None = None,
        session_log_path: str | None = None,
    ):
        """Return an executor on this node with no ``ROCR_VISIBLE_DEVICES`` mask.

        After ``compute_partition.set`` the driver may expose more logical GPUs
        than the session-start slot list (SPX cards vs CPX slices). Tests that
        must see every partition use this instead of ``make_executor``.
        """
        from framework.logging.test_logger import TestLogger  # pylint: disable=import-outside-toplevel

        effective_log = log_path or getattr(self, "_log_path", None)
        effective_session_log = session_log_path or getattr(self, "_session_log_path", None)
        tl = TestLogger(
            test_id=test_id,
            node_label=self.node_spec.label,
            gpu_label="unmasked",
            log_path=effective_log,
            session_log_path=effective_session_log,
        )
        if self.node_spec.is_local:
            from framework.executors.cpu_executor import CpuExecutor  # pylint: disable=import-outside-toplevel

            return CpuExecutor(stream_stdout=True, stream_stderr=False, log_path=None, test_logger=tl)

        from framework.executors.ssh_executor import (  # pylint: disable=import-outside-toplevel
            SshExecutor as _SshUnmasked,
        )

        ssh_unmasked: _SshUnmasked = self.slots[0]._ssh  # type: ignore[assignment]
        ssh_unmasked.gpu_indices = []
        ssh_unmasked.test_logger = tl
        return ssh_unmasked


# ---------------------------------------------------------------------------
# NodePool — fleet manager
# ---------------------------------------------------------------------------


class NodePool:
    """Fleet manager: discovers GPUs, provides file-locked slot acquisition.

    At construction time, ``NodePool`` runs GPU detection on all nodes in
    parallel (via ``ThreadPoolExecutor``).  Each node gets its own
    ``GpuAllocator``.  Slot acquisition (``acquire_slot()``) picks the best
    available (node, GPU) pair, acquires a ``GpuFileLock`` for cross-process
    exclusivity, and returns a ``NodeSlot``.

    LOCAL mode (no ``--remote-node``):
        Pass ``node_specs=[NodeSpec(hostname="localhost", label="localhost")]``.
        No SSH connections are opened.  ``GpuDetector(ssh_executor=None)``
        runs detection locally.

    REMOTE mode:
        Pass ``node_specs`` from ``HostConfigLoader.load(host_yaml_path)``.
        One ``SshExecutor`` is opened per remote node for GPU detection
        and for subsequent test execution.

    Attributes:
        node_specs:  Ordered list of node descriptors.
        _allocators: Per-node ``GpuAllocator`` keyed by ``node_spec.label``.
        _ssh_sessions: Per-node ``SshExecutor`` (remote only).
        _pool_lock:  Mutex protecting cross-node slot selection.
    """

    def __init__(  # pylint: disable=too-many-positional-arguments
        self,
        node_specs: list[NodeSpec],
        rock_dir: str | None = None,
        headroom_gb: float = 0.0,
        detect_timeout: float = 60.0,
        prefilled_gpus: dict[str, list[GpuInfo]] | None = None,
        artifact_dir: str | None = None,
        detector_override: AbstractGpuDetector | None = None,
    ) -> None:
        """Discover GPUs on all nodes and initialise per-node allocators.

        Args:
            node_specs:     Ordered list of node descriptors to manage.
            rock_dir:       TheRock/ROCm install path passed to ``GpuDetector``
                            for container fallback.
            headroom_gb:    VRAM headroom per GPU (passed to ``GpuAllocator``).
            detect_timeout: Seconds allowed for parallel GPU detection
                            (default 60 s; increase for slow SSH connections).
            prefilled_gpus: Pre-detected GPU lists keyed by node label.  When
                            provided, GPU detection is skipped and allocators
                            are built directly from this mapping.  Used by
                            xdist workers that receive topology from the master
                            to avoid redundant and potentially flaky re-detection.
            artifact_dir:   Directory for GPU info diagnostic logs (forwarded to
                            ``GpuDetector``).  When ``None``, the value is read
                            from ``FrameworkSection.artifact_dir`` in ``loader.py``.
        """
        self.node_specs = list(node_specs)
        self._allocators: dict[str, GpuAllocator] = {}
        self._ssh_sessions: dict[str, object] = {}  # label → SshExecutor
        self._pool_lock = threading.Lock()
        # Signalled by release()/release_multi() so acquire_specific_slot/slots
        # can wake immediately instead of sleeping the full 0.5 s poll interval.
        self._slot_released = threading.Event()
        self._rock_dir = rock_dir
        self._node_hold: MultiGpuSlots | None = None
        self._headroom_gb = headroom_gb
        self._detector_override = detector_override
        if artifact_dir is None:
            from framework.config.loader import FrameworkSection  # pylint: disable=import-outside-toplevel

            artifact_dir = FrameworkSection().artifact_dir
        self._artifact_dir = artifact_dir

        if prefilled_gpus is not None:
            self._init_from_prefilled(prefilled_gpus)
        else:
            self._detect_all(detect_timeout)

    # ------------------------------------------------------------------
    # GPU detection
    # ------------------------------------------------------------------

    def _init_from_prefilled(self, prefilled: dict[str, list[GpuInfo]]) -> None:
        """Build per-node allocators from a pre-detected GPU map (xdist worker mode).

        Skips SSH connections and ``lspci``/``amd-smi`` detection entirely.
        Called instead of ``_detect_all`` when the master already serialized
        the GPU topology and passed it via xdist ``workerinput``.

        Args:
            prefilled: Mapping of node label → list of ``GpuInfo`` as detected
                       by the master process.
        """

        class _StaticDetector:
            def __init__(self, gpu_list: list) -> None:
                self._gpus = gpu_list

            def detect(self) -> list:
                return list(self._gpus)

        for spec in self.node_specs:
            gpus = prefilled.get(spec.label, [])
            allocator = GpuAllocator(
                detector=_StaticDetector(gpus),  # type: ignore[arg-type]
                headroom_gb=self._headroom_gb,
            )
            self._allocators[spec.label] = allocator
            logger.info(
                "NodePool (worker): %s — using %d pre-detected GPU(s): %s",
                spec.label,
                len(gpus),
                [f"GPU-{g.index}({g.arch})" for g in gpus],
            )

    def _detect_all(self, timeout: float) -> None:
        """Detect GPUs on all nodes in parallel and build per-node allocators."""
        with ThreadPoolExecutor(max_workers=len(self.node_specs) or 1) as pool:
            futures = {pool.submit(self._detect_node, spec): spec for spec in self.node_specs}
            for fut in as_completed(futures, timeout=timeout):
                spec = futures[fut]
                try:
                    fut.result()
                except Exception as exc:  # pylint: disable=broad-exception-caught
                    logger.warning("GPU detection failed for node %s: %s", spec.label, exc)

    def _detect_node(self, spec: NodeSpec) -> None:
        """Detect GPUs on *spec* and register the allocator."""
        ssh = None
        if not spec.is_local:
            from framework.executors.ssh_executor import SshExecutor  # pylint: disable=import-outside-toplevel

            ssh = SshExecutor(
                host=spec.hostname,
                user=spec.username,
                key_path=spec.ssh_key,
                password=spec.password,
                remote_platform=spec.platform,
            )
            self._ssh_sessions[spec.label] = ssh
            logger.info("NodePool: opened SSH session to %s (%s)", spec.label, spec.hostname)

        detector = self._detector_override or _get_gpu_detector(
            rock_dir=self._rock_dir,
            ssh_executor=ssh,
            artifact_dir=self._artifact_dir,
            remote_platform=ssh.remote_platform if ssh is not None else None,
        )
        gpus = detector.detect()

        # Filter by the NodeSpec arch when set.  This handles heterogeneous runners
        # that expose multiple GPU architectures (e.g. gfx1030 + gfx1201) so that
        # each CI job only allocates slots for its target GPU.  Only applied when
        # the detected arch is known (not "unknown") to avoid discarding GPUs on
        # setups where KFD/amd-smi enrichment is unavailable.
        if spec.gpu_arch and any(g.arch != "unknown" for g in gpus):
            filtered = [g for g in gpus if g.arch == spec.gpu_arch]
            if filtered:
                logger.info(
                    "NodePool: %s — arch filter '%s' applied: %d/%d GPU(s) retained",
                    spec.label,
                    spec.gpu_arch,
                    len(filtered),
                    len(gpus),
                )
                gpus = filtered
            else:
                detected_arches = sorted({g.arch for g in gpus})
                logger.error(
                    "NodePool: %s — arch filter '%s' matched no GPU.\n"
                    "  Detected GPU(s) on this node: %s\n"
                    "  Available arch(es): %s\n"
                    "  Hint: verify --gpu-arch (local) or GPU_ARCH: (host.yaml) matches one "
                    "of the above. Check output/artifacts/%s_gpu_info.log for full amd-smi output.\n"
                    "  Falling back to all %d GPU(s) to avoid an empty pool — "
                    "tests may run on the wrong device.",
                    spec.label,
                    spec.gpu_arch,
                    [f"GPU-{g.index}({g.arch}, {g.vram_mb}MB)" for g in gpus],
                    detected_arches,
                    spec.label.replace(" ", "_").replace("/", "_").replace(":", "_"),
                    len(gpus),
                )

        class _StaticDetector:
            """Wrap a pre-detected list so GpuAllocator can call detect()."""

            def __init__(self, gpu_list):
                self._gpus = gpu_list

            def detect(self):
                return list(self._gpus)

        allocator = GpuAllocator(
            detector=_StaticDetector(gpus),  # type: ignore[arg-type]
            headroom_gb=self._headroom_gb,
        )
        self._allocators[spec.label] = allocator
        logger.info(
            "NodePool: %s — detected %d GPU(s): %s",
            spec.label,
            len(gpus),
            [f"GPU-{g.index}({g.arch})" for g in gpus],
        )

    # ------------------------------------------------------------------
    # Topology reporting
    # ------------------------------------------------------------------

    def total_gpu_slots(self) -> int:
        """Return the total number of GPU slots across all nodes."""
        total = 0
        for allocator in self._allocators.values():
            total += len(allocator._pool)
        return total

    def max_gpus_per_node(self) -> int:
        """Return the largest GPU pool size among all nodes (0 if none detected).

        Used to resolve ``@pytest.mark.gpu_count("ALL")`` for same-node multi-GPU
        acquisition, where ALL means every GPU on the chosen node.
        """
        return max((len(alloc._pool) for alloc in self._allocators.values()), default=0)

    def pool_status(self) -> tuple[int, int]:
        """Return ``(available_slots, total_slots)`` across all nodes.

        Thread-safe: reads each allocator's ``_available`` set under its lock
        so the snapshot is consistent even when xdist workers are concurrently
        acquiring and releasing slots.

        Returns:
            Tuple of ``(available, total)`` GPU slot counts.
        """
        available = 0
        total = 0
        for allocator in self._allocators.values():
            with allocator._lock:
                available += len(allocator._available)
            total += len(allocator._pool)
        return available, total

    def topology_summary(self) -> str:
        """Return a one-line topology description for session start output.

        Example: ``"localhost(2)"`` or ``"AXA-01(4) + AXA-02(4)"``

        Returns:
            Human-readable topology string.
        """
        parts = []
        for spec in self.node_specs:
            alloc = self._allocators.get(spec.label)
            count = len(alloc._pool) if alloc else 0
            parts.append(f"{spec.label}({count})")
        return " + ".join(parts)

    def _vram_requirement_detail(
        self,
        vram_required_gb: float,
        count: int = 1,
        node_label: str | None = None,
    ) -> str:
        """Return a human-readable VRAM capability summary for allocation errors."""
        if vram_required_gb <= 0:
            return ""

        node_parts = []
        eligible_node_count = 0
        for spec in self.node_specs:
            if node_label is not None and spec.label != node_label:
                continue
            alloc = self._allocators.get(spec.label)
            gpus = list(alloc._pool) if alloc else []
            eligible = [gpu for gpu in gpus if (gpu.vram_mb / 1024) - self._headroom_gb >= vram_required_gb]
            if len(eligible) >= count:
                eligible_node_count += 1
            vram_bits = ", ".join(f"GPU-{gpu.index}={gpu.vram_mb / 1024:.1f}GB" for gpu in gpus)
            node_parts.append(f"{spec.label}: {vram_bits or 'no GPUs'} ({len(eligible)} eligible)")

        scope = "selected node" if node_label is not None else "any node"
        return (
            f"VRAM requirement: >= {vram_required_gb:g}GB per GPU, "
            f"need {count} eligible GPU(s) on {scope}; "
            f"detected VRAM: {'; '.join(node_parts) or 'no matching nodes'}; "
            f"headroom reserve: {self._headroom_gb:g}GB; "
            f"nodes satisfying requirement: {eligible_node_count}."
        )

    def _has_vram_capacity(
        self,
        vram_required_gb: float,
        count: int = 1,
        node_label: str | None = None,
    ) -> bool:
        """Return whether the detected topology can ever satisfy a VRAM request."""
        if vram_required_gb <= 0:
            return True
        for spec in self.node_specs:
            if node_label is not None and spec.label != node_label:
                continue
            alloc = self._allocators.get(spec.label)
            if alloc is None:
                continue
            eligible = [gpu for gpu in alloc._pool if (gpu.vram_mb / 1024) - self._headroom_gb >= vram_required_gb]
            if len(eligible) >= count:
                return True
        return False

    # ------------------------------------------------------------------
    # Slot acquisition
    # ------------------------------------------------------------------

    def acquire_slot(  # noqa: C901  # pylint: disable=too-many-locals,too-many-branches
        self,
        vram_required_gb: float = 0.0,
        wait_timeout_secs: float = 300.0,
        test_id: str = "",
    ) -> NodeSlot:
        """Acquire one GPU slot from any available node.

        Iterates ``node_specs`` in order, attempting to acquire from each
        node's ``GpuAllocator``.  The first successful allocation acquires
        the corresponding ``GpuFileLock`` and returns a ``NodeSlot``.

        When all nodes are exhausted without a successful allocation, the
        call polls every 0.5 seconds until *wait_timeout_secs* expires.

        GPU allocation is architecture-agnostic.  ``--gpu-arch`` is passed
        to compilation (``--offload-arch``) but does not filter slot selection.

        Args:
            vram_required_gb:  Minimum VRAM needed (GB).
            wait_timeout_secs: Seconds to wait when no slot is immediately
                               available (default 30 s).
            test_id:           Test function name recorded in the GPU lock
                               metadata file for cross-process tracking.

        Returns:
            ``NodeSlot`` with an active ``GpuFileLock``.

        Raises:
            RuntimeError: If no slot is available within *wait_timeout_secs*.
        """
        if not self._has_vram_capacity(vram_required_gb):
            raise RuntimeError(
                "NodePool: no detected GPU satisfies the test VRAM requirement. "
                f"{self._vram_requirement_detail(vram_required_gb)} "
                f"Topology: {self.topology_summary()}."
            )

        deadline = time.monotonic() + wait_timeout_secs

        while True:
            # ------------------------------------------------------------------
            # Priority check — before attempting acquisition.
            # If a multi-GPU waiter is registered in PendingAcquisitionTracker
            # and taking one GPU would leave fewer slots than it needs, yield.
            # This is cross-process: the tracker file is shared across xdist workers.
            # ------------------------------------------------------------------
            yielded = False
            for spec in self.node_specs:
                alloc = self._allocators.get(spec.label)
                gpu_indices = [g.index for g in alloc._pool] if alloc else []
                tracker = PendingAcquisitionTracker(spec.label)
                if tracker.should_yield(gpu_indices):
                    logger.debug(
                        "acquire_slot: yielding to pending multi-GPU waiter on %s",
                        spec.label,
                    )
                    yielded = True
                    break

            if not yielded:
                with self._pool_lock:
                    for spec in self.node_specs:
                        alloc = self._allocators.get(spec.label)
                        if alloc is None:
                            continue

                        # Try every GPU on this node before moving to the next.
                        # When a file lock fails, keep the GPU "allocated" in-memory
                        # (out of _available) so alloc.allocate() skips it and picks
                        # the next GPU.  Release all temporarily-held GPUs after the
                        # scan completes (success or exhaustion).
                        skipped: list[GpuInfo] = []
                        found_slot: NodeSlot | None = None

                        while found_slot is None:
                            try:
                                gpu_info = alloc.allocate(
                                    vram_required_gb=vram_required_gb,
                                    wait_timeout_secs=0.0,  # non-blocking
                                )
                            except RuntimeError:
                                break  # No more GPUs available on this node

                            # Acquire the file lock for cross-process safety.
                            # Use non-blocking (timeout=0.0) — the outer polling loop
                            # handles the wait.  This prevents blocking inside _pool_lock
                            # and avoids the 5 s x N stall that caused worker deadlocks.
                            file_lock = GpuFileLock(
                                node_label=spec.label,
                                gpu_index=gpu_info.index,
                            )
                            try:
                                file_lock.acquire(timeout=0.0, test_id=test_id)
                                # Success — release any GPUs we held during the scan.
                                for skipped_gpu in skipped:
                                    alloc.release(skipped_gpu)
                                ssh = self._ssh_sessions.get(spec.label)
                                found_slot = NodeSlot(
                                    node_spec=spec,
                                    gpu_info=gpu_info,
                                    _file_lock=file_lock,
                                    _ssh=ssh,
                                )
                            except RuntimeError:
                                # Lock held by another process — do NOT release
                                # gpu_info yet.  Keeping it out of _available forces
                                # the next alloc.allocate() call to pick a different
                                # GPU on this node instead of retrying the same one.
                                skipped.append(gpu_info)

                        # Restore any GPUs temporarily held during the scan.
                        for skipped_gpu in skipped:
                            alloc.release(skipped_gpu)

                        if found_slot is not None:
                            return found_slot

            if time.monotonic() >= deadline:
                vram_detail = self._vram_requirement_detail(vram_required_gb)
                raise RuntimeError(
                    f"NodePool: no GPU slot available after {wait_timeout_secs}s. "
                    f"{vram_detail + ' ' if vram_detail else ''}"
                    f"Topology: {self.topology_summary()}. "
                    "Consider using --gpu-acquire-timeout to increase the timeout."
                )

            logger.debug(
                "NodePool: no slot available, waiting 0.5s (%.1fs remaining)",
                max(0.0, deadline - time.monotonic()),
            )
            time.sleep(0.5)

    def acquire_slots(  # noqa: C901  # pylint: disable=too-many-locals,too-many-positional-arguments
        self,
        count: int,
        node_label: str | None = None,
        vram_required_gb: float = 0.0,
        wait_timeout_secs: float = 300.0,
        test_id: str = "",
    ) -> MultiGpuSlots:
        """Acquire *count* GPU slots from the SAME node (intra-node multi-GPU).

        All acquired slots come from one node.  If *node_label* is specified,
        only that node is tried.  Otherwise, the first node with enough
        available slots is chosen.

        The acquisition is all-or-nothing: if a node cannot provide all
        *count* GPUs simultaneously, the call waits and retries.

        GPU allocation is architecture-agnostic.  ``--gpu-arch`` is used for
        compilation (``--offload-arch``) but does not filter slot selection.

        Args:
            count:             Number of GPUs to acquire.
            node_label:        Specific node to allocate from (``None`` = any).
            vram_required_gb:  Minimum VRAM per GPU (GB).
            wait_timeout_secs: Seconds to wait when not enough slots are
                               immediately available (default 30 s).

        Returns:
            ``MultiGpuSlots`` with ``count`` active slots from one node.

        Raises:
            RuntimeError: If *count* slots are unavailable within the timeout.
        """
        if not self._has_vram_capacity(vram_required_gb, count=count, node_label=node_label):
            raise RuntimeError(
                "NodePool: no detected node satisfies the test VRAM requirement. "
                f"{self._vram_requirement_detail(vram_required_gb, count=count, node_label=node_label)} "
                f"Topology: {self.topology_summary()}."
            )

        deadline = time.monotonic() + wait_timeout_secs

        # Register intent in the cross-process pending tracker so that
        # single-GPU callers (acquire_slot) yield rather than taking slots
        # we need.  Each candidate node gets its own registration because
        # we don't yet know which node will satisfy the request.
        candidates_for_reg = [s for s in self.node_specs if s.label == node_label] if node_label else self.node_specs
        tracker_regs: dict[str, str] = {}  # node_label → request_id
        for spec in candidates_for_reg:
            tracker = PendingAcquisitionTracker(spec.label)
            req_id = tracker.register(count=count, timeout_at=deadline)
            tracker_regs[spec.label] = req_id
            logger.debug(
                "acquire_slots: registered pending request for %d GPU(s) on %s (req=%s)",
                count,
                spec.label,
                req_id[:8],
            )

        try:
            while True:
                with self._pool_lock:
                    candidates = (
                        [s for s in self.node_specs if s.label == node_label] if node_label else self.node_specs
                    )
                    for spec in candidates:
                        alloc = self._allocators.get(spec.label)
                        if alloc is None:
                            continue
                        acquired: list[NodeSlot] = []
                        try:
                            for _ in range(count):
                                gpu = alloc.allocate(
                                    vram_required_gb=vram_required_gb,
                                    wait_timeout_secs=0.0,
                                )
                                # CRITICAL: acquire file lock non-blocking. If it
                                # fails, release the in-memory slot BEFORE raising so
                                # that the GPU is not phantom-allocated in this worker's
                                # _available set.  Without this, workers accumulate
                                # "ghost" allocations and eventually see an empty
                                # _available set while no file locks are actually held
                                # — causing all workers to hang until timeout.
                                file_lock = GpuFileLock(
                                    node_label=spec.label,
                                    gpu_index=gpu.index,
                                )
                                try:
                                    file_lock.acquire(timeout=0.0, test_id=test_id)
                                except RuntimeError:
                                    alloc.release(gpu)  # restore before raising
                                    raise
                                ssh = self._ssh_sessions.get(spec.label)
                                acquired.append(
                                    NodeSlot(
                                        node_spec=spec,
                                        gpu_info=gpu,
                                        _file_lock=file_lock,
                                        _ssh=ssh,
                                    )
                                )
                        except RuntimeError:
                            # Not enough GPUs on this node — release fully-acquired slots.
                            # The GPU that failed the file lock is already released above.
                            for slot in acquired:
                                slot._file_lock.release()
                                alloc.release(slot.gpu_info)
                            acquired = []
                            continue

                        if acquired:
                            return MultiGpuSlots(slots=acquired, node_spec=spec)

                if time.monotonic() >= deadline:
                    vram_detail = self._vram_requirement_detail(
                        vram_required_gb,
                        count=count,
                        node_label=node_label,
                    )
                    raise RuntimeError(
                        f"NodePool: cannot acquire {count} GPU slots from one node "
                        f"after {wait_timeout_secs}s. "
                        f"{vram_detail + ' ' if vram_detail else ''}"
                        f"Topology: {self.topology_summary()}"
                    )
                logger.debug(
                    "NodePool: %d-GPU slots not available, waiting 0.5s (%.1fs remaining)",
                    count,
                    max(0.0, deadline - time.monotonic()),
                )
                time.sleep(0.5)

        finally:
            # Deregister on success OR timeout so single-GPU callers
            # stop yielding once the competition for these slots is resolved.
            for lbl, req_id in tracker_regs.items():
                PendingAcquisitionTracker(lbl).deregister(req_id)

    def acquire_specific_slot(
        self,
        gpu_index: int,
        wait_timeout_secs: float = 300.0,
        test_id: str = "",
    ) -> NodeSlot:
        """Acquire a specific GPU index from whichever node owns it.

        Scans all nodes to find the one that owns *gpu_index*, then acquires
        that GPU by index (bypassing NUMA best-fit selection).  Used by
        ``@pytest.mark.gpu_indices([N])`` and ``manual_gpu_allocator.acquire(N)``.

        Args:
            gpu_index:         Exact GPU index to acquire.
            wait_timeout_secs: Seconds to wait if the GPU is held (default 300 s).
            test_id:           Test function name for the GPU lock metadata file.

        Returns:
            ``NodeSlot`` with an active ``GpuFileLock``.

        Raises:
            ValueError:   If *gpu_index* is not found on any node.
            RuntimeError: If the GPU cannot be acquired within *wait_timeout_secs*.
        """
        # Find which node owns this GPU index.
        target_spec = target_alloc = None
        for spec in self.node_specs:
            alloc = self._allocators.get(spec.label)
            if alloc and any(g.index == gpu_index for g in alloc._pool):
                target_spec, target_alloc = spec, alloc
                break
        if target_alloc is None:
            all_indices = [g.index for a in self._allocators.values() for g in a._pool]
            raise ValueError(
                f"GPU index {gpu_index} not found on any node. " f"Available indices: {sorted(all_indices)}"
            )
        assert target_spec is not None  # set together with target_alloc above

        deadline = time.monotonic() + wait_timeout_secs
        # Register intent so acquire_slot() callers yield rather than consuming
        # the specific GPU we are waiting for (mirrors acquire_slots() priority).
        tracker = PendingAcquisitionTracker(target_spec.label)
        req_id = tracker.register(count=1, timeout_at=deadline)
        try:
            while True:
                with self._pool_lock:
                    try:
                        gpu_info = target_alloc.allocate_specific(gpu_index, wait_timeout_secs=0.0)
                    except RuntimeError:
                        pass
                    else:
                        file_lock = GpuFileLock(node_label=target_spec.label, gpu_index=gpu_index)
                        try:
                            file_lock.acquire(timeout=0.0, test_id=test_id)
                            ssh = self._ssh_sessions.get(target_spec.label)
                            return NodeSlot(node_spec=target_spec, gpu_info=gpu_info, _file_lock=file_lock, _ssh=ssh)
                        except RuntimeError:
                            target_alloc.release(gpu_info)  # file lock failed — restore in-memory slot
                            # If the holder process is no longer alive, the kernel has
                            # already released the flock — retry immediately instead of
                            # sleeping.  This recovers stuck slots from crashed workers.
                            if not file_lock.holder_is_alive():
                                logger.warning(
                                    "NodePool: GPU %d lock held by dead process — retrying immediately",
                                    gpu_index,
                                )
                                time.sleep(0.05)
                                continue

                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"NodePool: GPU index {gpu_index} not acquired within {wait_timeout_secs}s. "
                        f"Topology: {self.topology_summary()}"
                    )
                logger.debug(
                    "NodePool: GPU %d unavailable, retrying (%.1fs remaining)",
                    gpu_index,
                    deadline - time.monotonic(),
                )
                self._slot_released.clear()
                self._slot_released.wait(timeout=0.5)
        finally:
            tracker.deregister(req_id)

    def _try_acquire_index_set(self, target_spec, target_alloc, gpu_indices: list[int], test_id: str):
        """Attempt to acquire all *gpu_indices* atomically; return list of slots or None.

        Must be called under ``self._pool_lock``.  Rolls back any partially
        acquired slots on failure and returns ``None`` so the caller can retry.
        """
        acquired: list[NodeSlot] = []
        for idx in gpu_indices:
            try:
                gpu_info = target_alloc.allocate_specific(idx, wait_timeout_secs=0.0)
            except RuntimeError:
                break
            file_lock = GpuFileLock(node_label=target_spec.label, gpu_index=idx)
            try:
                file_lock.acquire(timeout=0.0, test_id=test_id)
            except RuntimeError:
                target_alloc.release(gpu_info)
                if not file_lock.holder_is_alive():
                    logger.warning(
                        "NodePool: GPU %d lock held by dead process — retrying immediately",
                        idx,
                    )
                break
            ssh = self._ssh_sessions.get(target_spec.label)
            acquired.append(NodeSlot(node_spec=target_spec, gpu_info=gpu_info, _file_lock=file_lock, _ssh=ssh))
        else:
            return acquired  # all indices acquired successfully

        # Partial acquisition — roll back everything collected so far.
        for slot in acquired:
            slot._file_lock.release()
            target_alloc.release(slot.gpu_info)
        return None

    def acquire_specific_slots(
        self,
        gpu_indices: list[int],
        wait_timeout_secs: float = 300.0,
        test_id: str = "",
    ) -> MultiGpuSlots:
        """Acquire all listed GPU indices from the node that owns them all.

        All-or-nothing: every index must reside on the same node and be
        acquirable simultaneously.  Used by ``@pytest.mark.gpu_indices([0, 2])``.

        Args:
            gpu_indices:       Exact GPU indices to acquire (must all be on one node).
            wait_timeout_secs: Seconds to wait when GPUs are transiently unavailable.
            test_id:           Test function name for GPU lock metadata files.

        Returns:
            ``MultiGpuSlots`` holding all requested slots.

        Raises:
            ValueError:   If no single node owns all requested indices.
            RuntimeError: If the slots cannot be acquired within *wait_timeout_secs*.
        """
        # Find the node that owns every requested index.
        target_spec = target_alloc = None
        for spec in self.node_specs:
            alloc = self._allocators.get(spec.label)
            if alloc:
                pool_set = {g.index for g in alloc._pool}
                if all(idx in pool_set for idx in gpu_indices):
                    target_spec, target_alloc = spec, alloc
                    break
        if target_alloc is None:
            raise ValueError(
                f"No single node owns all GPU indices {gpu_indices}. " f"Topology: {self.topology_summary()}"
            )
        assert target_spec is not None  # set together with target_alloc above

        deadline = time.monotonic() + wait_timeout_secs
        # Register intent so acquire_slot() callers yield rather than consuming
        # slots we need (mirrors acquire_slots() priority protocol).
        tracker = PendingAcquisitionTracker(target_spec.label)
        req_id = tracker.register(count=len(gpu_indices), timeout_at=deadline)
        try:
            while True:
                with self._pool_lock:
                    slots = self._try_acquire_index_set(target_spec, target_alloc, gpu_indices, test_id)
                    if slots is not None:
                        return MultiGpuSlots(slots=slots, node_spec=target_spec)

                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"NodePool: GPU indices {gpu_indices} not all acquired within {wait_timeout_secs}s. "
                        f"Topology: {self.topology_summary()}"
                    )
                logger.debug(
                    "NodePool: indices %s unavailable, retrying (%.1fs remaining)",
                    gpu_indices,
                    deadline - time.monotonic(),
                )
                self._slot_released.clear()
                self._slot_released.wait(timeout=0.5)
        finally:
            tracker.deregister(req_id)

    def acquire_multi_node(  # pylint: disable=too-many-positional-arguments
        self,
        gpu_count_per_node: int | str = 1,
        vram_required_gb: float = 0.0,
        wait_timeout_secs: float = 30.0,
        test_id: str = "",
    ) -> list[MultiGpuSlots]:
        """Acquire *gpu_count_per_node* GPU slots from EACH node in the fleet.

        Used for multi-node tests (``@pytest.mark.e2e.multinode``) that need
        one or more GPUs from every available node simultaneously.

        GPU allocation is architecture-agnostic.  ``--gpu-arch`` is used for
        compilation (``--offload-arch``) but does not filter slot selection.

        Args:
            gpu_count_per_node: GPUs to acquire from each node (default 1).
            vram_required_gb:   Minimum VRAM per GPU (GB).
            wait_timeout_secs:  Total wait timeout for acquiring all nodes (s).

        Returns:
            List of ``MultiGpuSlots``, one per node.

        Raises:
            RuntimeError: If any node cannot provide the requested slots.
        """
        want_all = isinstance(gpu_count_per_node, str) and gpu_count_per_node.strip().lower() == GPU_COUNT_ALL
        result: list[MultiGpuSlots] = []
        for spec in self.node_specs:
            if want_all:
                alloc = self._allocators.get(spec.label)
                count = len(alloc._pool) if alloc else 0
            else:
                count = int(gpu_count_per_node)
            slots = self.acquire_slots(
                count=count,
                node_label=spec.label,
                vram_required_gb=vram_required_gb,
                wait_timeout_secs=wait_timeout_secs,
                test_id=test_id,
            )
            result.append(slots)
        return result

    # ------------------------------------------------------------------
    # Release
    # ------------------------------------------------------------------

    def release(self, slots: list[NodeSlot]) -> None:
        """Return *slots* to their per-node allocators and release file locks.

        Args:
            slots: List of ``NodeSlot`` previously returned by an acquire method.
        """
        for slot in slots:
            alloc = self._allocators.get(slot.node_spec.label)
            if alloc is not None:
                alloc.release(slot.gpu_info)
            slot._file_lock.release()
            logger.debug(
                "NodePool: released %s GPU-%d",
                slot.node_spec.label,
                slot.gpu_info.index,
            )
        # Wake any intra-process waiters in acquire_specific_slot/slots so they
        # retry immediately instead of sleeping the remainder of their 0.5 s poll.
        self._slot_released.set()

    def release_multi(self, multi: MultiGpuSlots) -> None:
        """Release all slots in a ``MultiGpuSlots`` group.

        Args:
            multi: ``MultiGpuSlots`` previously returned by ``acquire_slots()``.
        """
        self.release(multi.slots)

    @property
    def rock_dir(self) -> str | None:
        """TheRock/ROCm install path used for GPU detection and ``amd-smi``."""
        return self._rock_dir

    @property
    def node_hold(self) -> MultiGpuSlots | None:
        """Slots held by ``hold_node``, or ``None`` when no partition switch is active."""
        return self._node_hold

    def ssh_for(self, spec: NodeSpec):
        """Return the SSH session for *spec*, opening one if the pool has none.

        Local specs return ``None``. xdist workers built from a prefilled GPU
        list have an empty session map until this is called — that is not the
        GPU host.
        """
        if spec.is_local:
            return None
        ssh = self._ssh_sessions.get(spec.label)
        if ssh is not None:
            return ssh
        from framework.executors.ssh_executor import SshExecutor  # pylint: disable=import-outside-toplevel

        ssh = SshExecutor(
            host=spec.hostname,
            user=spec.username,
            key_path=spec.ssh_key,
            password=spec.password,
            remote_platform=spec.platform,
        )
        self._ssh_sessions[spec.label] = ssh
        logger.info("NodePool: opened SSH session to %s (%s)", spec.label, spec.hostname)
        return ssh

    def attach_ssh(self, multi: MultiGpuSlots) -> None:
        """Attach ``ssh_for(multi.node_spec)`` to every slot that has no session."""
        ssh = self.ssh_for(multi.node_spec)
        if ssh is None:
            return
        for slot in multi.slots:
            if slot._ssh is None:
                slot._ssh = ssh

    def hold_node(self, *, test_id: str = "", wait_timeout_secs: float = 180.0) -> MultiGpuSlots:
        """Acquire every GPU on one node until ``release_hold``.

        Used by ``compute_partition`` so ``amd-smi set -C`` cannot run while
        another test owns a GPU on that node. ``target_executor`` reuses
        ``node_hold`` and must not release it.
        """
        if self._node_hold is not None:
            return self._node_hold
        count = self.max_gpus_per_node()
        if count < 1:
            raise RuntimeError("NodePool.hold_node: no GPUs detected")
        multi = self.acquire_slots(count=count, wait_timeout_secs=wait_timeout_secs, test_id=test_id)
        self.attach_ssh(multi)
        self._node_hold = multi
        logger.info("NodePool: holding %s GPU(s) on %s", multi.count, multi.node_spec.label)
        return multi

    def release_hold(self) -> None:
        """Release the slots acquired by ``hold_node``. Safe if nothing is held."""
        multi = self._node_hold
        self._node_hold = None
        if multi is not None:
            self.release_multi(multi)
            logger.info("NodePool: released hold on %s", multi.node_spec.label)

    def switch_executor(self, multi: MultiGpuSlots | None = None):
        """Unmasked executor on the GPU host that will run the tests.

        Local node: ``CpuExecutor`` (no ``ROCR_VISIBLE_DEVICES``). Remote: the
        slot SSH session, opened via ``ssh_for`` when the pool has none.
        """
        held = multi if multi is not None else self._node_hold
        if held is None:
            raise RuntimeError(
                "NodePool.switch_executor: no held node. An empty _ssh_sessions map is not the GPU host."
            )
        spec = held.node_spec
        if spec.is_local:
            from framework.executors.cpu_executor import CpuExecutor  # pylint: disable=import-outside-toplevel

            logger.info("compute_partition: local switch on %s via CpuExecutor", spec.hostname)
            return CpuExecutor(stream_stdout=True, stream_stderr=False)
        self.attach_ssh(held)
        ssh = held.slots[0]._ssh if held.slots else None
        if ssh is None:
            raise RuntimeError(
                f"NodePool.switch_executor: node {spec.label} ({spec.hostname}) is not this pytest "
                "host and has no SSH session. An empty _ssh_sessions map is not the GPU host."
            )
        return ssh

    # ------------------------------------------------------------------
    # Session cleanup
    # ------------------------------------------------------------------

    def close_ssh_sessions(self) -> None:
        """Close all SSH sessions opened for remote GPU detection and execution.

        Called by ``remote_node_plugin.pytest_sessionfinish``.
        Safe to call when no SSH sessions have been opened (local mode).
        """
        for label, ssh in list(self._ssh_sessions.items()):
            try:
                ssh.close()  # type: ignore[attr-defined]
                logger.debug("NodePool: closed SSH session to %s", label)
            except Exception as exc:  # pylint: disable=broad-exception-caught
                logger.warning("NodePool: error closing SSH session to %s: %s", label, exc)
        self._ssh_sessions.clear()

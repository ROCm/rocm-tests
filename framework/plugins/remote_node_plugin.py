# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
remote_node_plugin.py -- Location-transparent GPU test execution plugin.

Wires NodePool into pytest. Builds the pool at session start, registers topology
with xdist workers, and provides: target_executor, multi_gpu_fixture,
multi_node_fixture, node_pool.

CLI options: --remote-node, --gpu-acquire-timeout, --gpu-health-metrics,
             --monitor-gpu, --gpu-drain-secs, --gpu-drain-timeout.

Priority order (target_executor):
    1. --no-gpu          → DryRunExecutor
    2. --container-mode  → ContainerExecutor
    3. --remote-node     → SshExecutor
    4. (default)         → LocalExecutor
"""

from __future__ import annotations

from contextlib import contextmanager
import logging
import os

import pytest

from framework.common.helpers import executor_log_path, gpu_monitor_log_path
from framework.executors.executor_group import NodeExecutorGroup
from framework.markers.gpu_count import gpu_count_from_marker, resolve_gpu_count
from framework.nodes.node_pool import MultiGpuSlots, NodePool, NodeSlot
from framework.nodes.node_spec import HostConfigLoader, NodeSpec

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI option registration
# ---------------------------------------------------------------------------


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register remote-node and scheduling CLI options."""
    group = parser.getgroup("rocm-nodes", "ROCm node fleet options")
    group.addoption(
        "--remote-node",
        action="store",
        default=None,
        metavar="PATH",
        help=(
            "Path to a host.yaml file defining remote GPU nodes.  "
            "When set, GPU tests are dispatched to the listed nodes via SSH.  "
            "When absent, tests run locally (same behaviour as before)."
        ),
    )
    group.addoption(
        "--gpu-acquire-timeout",
        action="store",
        type=float,
        default=180.0,
        metavar="SECS",
        help=(
            "Seconds a test will wait in the GPU slot queue before being skipped "
            "(default: 180 — 3 minutes).  The clock starts when the test's fixture "
            "begins trying to acquire a GPU slot.  For large suites or slow tests, "
            "increase this to at least (test_count / num_gpus) x avg_test_duration_secs."
        ),
    )
    group.addoption(
        "--gpu-health-metrics",
        nargs="?",
        const="",
        default=None,
        metavar="METRICS",
        help=(
            "Enable pre/post GPU health snapshots per test (captured by amd-smi "
            "once immediately BEFORE and once immediately AFTER each test body).  "
            "Without a value, uses health_metrics from rocm-test.toml.  "
            "Override metric list: --gpu-health-metrics temp,vram,ecc  "
            "Valid: temp,vram,util,ecc,clock.  Has no effect when --no-gpu is active."
        ),
    )
    group.addoption(
        "--monitor-gpu",
        action="store_true",
        default=False,
        help=(
            "Enable continuous background GPU metric polling while the test runs.  "
            "Samples are written to output/artifacts/executor-logs/<test>_gpu_monitor.log "
            "at the interval set by monitor_interval_secs in rocm-test.toml.  "
            "The poller stops automatically when the test ends.  "
            "Has no effect when --no-gpu is active."
        ),
    )
    group.addoption(
        "--gpu-drain-secs",
        action="store",
        type=float,
        default=0.5,
        metavar="SECS",
        help=(
            "Seconds to wait after a test finishes before releasing its GPU slot "
            "(sequential / non-xdist mode only, default 0.5).  "
            "In parallel (xdist) mode, amd-smi is polled instead — see --gpu-drain-timeout."
        ),
    )
    group.addoption(
        "--gpu-drain-timeout",
        action="store",
        type=float,
        default=30.0,
        metavar="SECS",
        help=(
            "Maximum seconds to wait for GPU VRAM to drain below the idle threshold "
            "during parallel (xdist) execution before releasing the slot anyway "
            "(default 30.0).  Has no effect in sequential mode."
        ),
    )


# ---------------------------------------------------------------------------
# GPU slot visibility helpers
# ---------------------------------------------------------------------------


def _write_to_session_log(session_log: str, msg: str) -> None:
    """Append *msg* to the session log file (append-safe, best-effort).

    Args:
        session_log: Absolute path to the session-wide log.
        msg:         Text line to append (newline added automatically).
    """
    import pathlib as _pathlib

    try:
        with _pathlib.Path(session_log).open("a", encoding="utf-8") as _f:
            _f.write(msg + "\n")
    except OSError:
        pass


def _console_slot_acquired(
    pool: NodePool,
    slot: NodeSlot,
    test_id: str,
    session_log: str | None = None,
) -> None:
    """Print and log a GPU slot acquisition event to the console.

    Always-on: printed directly so users see GPU→test mapping without
    needing ``--log-cli-level=INFO``.

    Format::

        [GPU ACQUIRE gw0] test_hip_runtime       -> localhost    | GPU-0  | Pool: 1/2 in use | PID 12345

    Args:
        pool:        Active ``NodePool`` for pool utilization query.
        slot:        The slot that was just acquired.
        test_id:     Test function name.
        session_log: Session-wide log path for appending (optional).
    """
    available, total = pool.pool_status()
    in_use = total - available
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    msg = (
        f"[GPU ACQUIRE {worker}] {test_id[:24]:<24} -> {slot.node_spec.label[:14]:<14}"
        f"| {slot.gpu_label:<8}| Pool: {in_use}/{total} in use | PID {os.getpid()}"
    )
    print(msg, flush=True)
    logger.info(msg)
    if session_log:
        _write_to_session_log(session_log, msg)


def _console_slot_released(
    pool: NodePool,
    slot: NodeSlot,
    test_id: str,
    elapsed: float,
    session_log: str | None = None,
) -> None:
    """Print and log a GPU slot release event to the console.

    Format::

        [GPU RELEASE gw0] test_hip_runtime       <- localhost    | GPU-0  | 12.3s | Pool: 2/2 in use

    Args:
        pool:        Active ``NodePool`` for pool utilization query.
        slot:        The slot that was just released.
        test_id:     Test function name.
        elapsed:     Wall-clock seconds the slot was held.
        session_log: Session-wide log path for appending (optional).
    """
    available, total = pool.pool_status()
    in_use = total - available
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    msg = (
        f"[GPU RELEASE {worker}] {test_id[:24]:<24} <- {slot.node_spec.label[:14]:<14}"
        f"| {slot.gpu_label:<8}| {elapsed:.1f}s | Pool: {in_use}/{total} in use"
    )
    print(msg, flush=True)
    logger.info(msg)
    if session_log:
        _write_to_session_log(session_log, msg)


def _console_multi_acquired(
    pool: NodePool,
    multi: MultiGpuSlots,
    test_id: str,
    session_log: str | None = None,
) -> None:
    """Print and log a multi-GPU slot acquisition event.

    Args:
        pool:        Active ``NodePool`` for pool utilization query.
        multi:       The ``MultiGpuSlots`` group that was acquired.
        test_id:     Test function name.
        session_log: Session-wide log path for appending (optional).
    """
    available, total = pool.pool_status()
    in_use = total - available
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    gpu_label = f"GPU-{','.join(str(s.gpu_info.index) for s in multi.slots)}"
    msg = (
        f"[GPU ACQUIRE {worker}] {test_id[:24]:<24} -> {multi.node_spec.label[:14]:<14}"
        f"| {gpu_label:<10}| Pool: {in_use}/{total} in use | PID {os.getpid()}"
    )
    print(msg, flush=True)
    logger.info(msg)
    if session_log:
        _write_to_session_log(session_log, msg)


def _console_multi_released(
    pool: NodePool,
    multi: MultiGpuSlots,
    test_id: str,
    elapsed: float,
    session_log: str | None = None,
) -> None:
    """Print and log a multi-GPU slot release event.

    Args:
        pool:        Active ``NodePool`` for pool utilization query.
        multi:       The ``MultiGpuSlots`` group that was released.
        test_id:     Test function name.
        elapsed:     Wall-clock seconds the slots were held.
        session_log: Session-wide log path for appending (optional).
    """
    available, total = pool.pool_status()
    in_use = total - available
    worker = os.environ.get("PYTEST_XDIST_WORKER", "main")
    gpu_label = f"GPU-{','.join(str(s.gpu_info.index) for s in multi.slots)}"
    msg = (
        f"[GPU RELEASE {worker}] {test_id[:24]:<24} <- {multi.node_spec.label[:14]:<14}"
        f"| {gpu_label:<10}| {elapsed:.1f}s | Pool: {in_use}/{total} in use"
    )
    print(msg, flush=True)
    logger.info(msg)
    if session_log:
        _write_to_session_log(session_log, msg)


# ---------------------------------------------------------------------------
# Private helpers shared by target_executor / multi_gpu_fixture / multi_node_fixture
# ---------------------------------------------------------------------------


def _resolve_session_log(config: pytest.Config, framework_config) -> str:
    """Return the session-wide log path as an absolute path, creating the directory if needed.

    Priority: ``config._session_log_path`` (set by ``reports_plugin.pytest_configure``)
    → ``framework_config.framework.session_log`` (from ``rocm-test.toml`` or code default).
    Always returns an absolute path so xdist workers writing from a different CWD land
    in the same file as the master process.
    """
    session_log = getattr(config, "_session_log_path", None)
    if session_log is None:
        import pathlib as _pathlib

        session_log = str(_pathlib.Path(framework_config.framework.session_log).resolve())
        _pathlib.Path(session_log).parent.mkdir(parents=True, exist_ok=True)
    return session_log


def _resolve_rock_dir(config: pytest.Config) -> str | None:
    """Resolve the TheRock/ROCm install path from CLI / env."""
    return (
        config.getoption("--rock-dir", default=None)
        or os.environ.get("ROCK_DIR")
        or os.environ.get("ROCM_TEST_THEROCK_ROCK_DIR")
    )


def _resolve_health_metrics(config: pytest.Config, framework_config) -> set[str] | None:
    """Return metric set for pre/post health snapshots, or None if disabled.

    Returns ``None`` when ``--gpu-health-metrics`` is not passed (feature off).
    Returns the toml default set when the flag is passed without a value.
    Returns a custom set when a comma-separated value is supplied.

    Args:
        config:           Active pytest config.
        framework_config: Loaded FrameworkConfig (provides gpu.health_metrics).

    Returns:
        Set of metric name strings, or None when the feature is disabled.
    """
    raw = config.getoption("--gpu-health-metrics", default=None)
    if raw is None:
        return None  # feature disabled
    if not raw:  # bare flag, no value → use toml defaults
        return set(framework_config.gpu.health_metrics)
    return {m.strip() for m in raw.split(",") if m.strip()}


def _resolve_monitor_config(framework_config) -> tuple[set[str], float, float]:
    """Return ``(metrics, interval_secs, duration_secs)`` for the background monitor.

    All values come from ``[gpu]`` section of rocm-test.toml (or env overrides).

    Args:
        framework_config: Loaded FrameworkConfig.

    Returns:
        Tuple of (metric set, poll interval, max duration in seconds).
        ``duration_secs == 0.0`` means the monitor runs until the test ends.
    """
    return (
        set(framework_config.gpu.monitor_metrics),
        framework_config.gpu.monitor_interval_secs,
        framework_config.gpu.monitor_duration_secs,
    )


def _monitoring_executor(slot_or_node_spec, rock_dir: str | None):
    """Return the right executor for amd-smi monitoring (no GPU env injection).

    Local node → ``CpuExecutor`` with optional ``rock_dir/bin`` prepended to PATH.
    Remote node → the slot's existing ``SshExecutor`` (``slot._ssh``), reused
    so no second SSH connection is opened.

    ``LocalExecutor`` is intentionally NOT used here: it injects
    ``ROCR_VISIBLE_DEVICES`` which restricts amd-smi's device view.

    Args:
        slot_or_node_spec: A ``NodeSlot`` (has ``.node_spec`` and ``._ssh``)
                           or a bare ``NodeSpec``.
        rock_dir:          Optional TheRock/ROCm install path.

    Returns:
        ``AbstractExecutor`` appropriate for running amd-smi on that node.
    """
    from framework.nodes.node_pool import NodeSlot

    spec = slot_or_node_spec.node_spec if isinstance(slot_or_node_spec, NodeSlot) else slot_or_node_spec
    if spec.is_local:
        from framework.executors.cpu_executor import CpuExecutor

        env: dict[str, str] = {}
        if rock_dir:
            env["PATH"] = f"{os.path.join(rock_dir, 'bin')}:{os.environ.get('PATH', '')}"
        return CpuExecutor(env_overrides=env, suppress_output_log=True)
    # Remote: reuse already-open SSH session — no new connection needed.
    return slot_or_node_spec._ssh


def _write_session_separator(session_log: str, test_name: str, phase: str, elapsed: float | None = None) -> None:
    """Append a test boundary separator to the session log.

    Writes a clearly delimited START or END block so the accumulated log is
    easy to navigate even when many tests run in sequence.

    Args:
        session_log: Absolute path to the session log file.
        test_name:   Test node name (``request.node.name``).
        phase:       ``"START"`` or ``"END"``.
        elapsed:     Wall-clock seconds the test held the GPU slot (END only).
    """
    import datetime as _dt
    import pathlib as _pathlib

    ts = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    separator = "=" * 72
    if phase == "START":
        line = f"\n{separator}\n=== [TEST START] {test_name} | {ts} ===\n{separator}\n"
    else:
        dur = f" | {elapsed:.1f}s" if elapsed is not None else ""
        line = f"{separator}\n=== [TEST END]   {test_name}{dur} | {ts} ===\n{separator}\n"
    try:
        with _pathlib.Path(session_log).open("a", encoding="utf-8") as _f:
            _f.write(line)
    except OSError:
        pass


def _drain_gpu_slots(
    config: pytest.Config,
    rock_dir: str | None,
    gpu_indices: list[int],
) -> None:
    """Wait for VRAM to drain on *gpu_indices* before releasing slots.

    In parallel (xdist) mode, polls ``amd-smi`` until VRAM drops below the
    idle threshold.  In sequential mode, a short fixed sleep is sufficient.

    Args:
        config:      Active pytest config (reads --gpu-drain-* options).
        rock_dir:    TheRock/ROCm install path for ``amd-smi`` lookup.
        gpu_indices: Physical GPU ordinals to drain (one per slot held).
    """
    import time as _time

    xdist_active = getattr(config.option, "numprocesses", None) not in (None, 0, "no", "")
    if xdist_active:
        from framework.gpu.drain import GpuDrainChecker

        drain_timeout = config.getoption("--gpu-drain-timeout", default=30.0)
        checker = GpuDrainChecker(rock_dir=rock_dir)
        for idx in gpu_indices:
            checker.wait_for_drain(gpu_index=idx, timeout_secs=drain_timeout)
    else:
        drain_secs = config.getoption("--gpu-drain-secs", default=0.5)
        if drain_secs > 0:
            _time.sleep(drain_secs)


# ---------------------------------------------------------------------------
# Session-level hooks
# ---------------------------------------------------------------------------


class _XdistTopologyPlugin:
    """Provides xdist-specific hooks for GPU topology passing master → workers.

    Registered only when ``pytest-xdist`` is installed.  When xdist is absent,
    this class is not registered and the hook never fires.
    """

    def __init__(self, config: pytest.Config) -> None:
        self._config = config

    def pytest_configure_node(self, node) -> None:
        """Pass GPU topology from xdist master to workers.

        Serializes the master's ``NodePool`` topology to JSON and injects it into
        ``workerinput`` so workers can rebuild the pool without re-running GPU
        detection.  This prevents NxM redundant SSH calls when many workers start.
        """
        import json

        pool: NodePool | None = getattr(self._config, "_node_pool", None)
        if pool is None:
            node.workerinput["_node_pool_topology"] = ""
            return

        # Serialize pre-detected GPU list per node so workers don't re-run detection.
        gpu_topology: dict[str, list[dict]] = {}
        for spec in pool.node_specs:
            alloc = pool._allocators.get(spec.label)
            if alloc is not None:
                gpu_topology[spec.label] = [
                    {
                        "index": g.index,
                        "arch": g.arch,
                        "vram_mb": g.vram_mb,
                        "numa_node": g.numa_node,
                    }
                    for g in alloc._pool
                ]

        topology = {
            "nodes": [
                {
                    "hostname": spec.hostname,
                    "username": spec.username,
                    "password": spec.password,
                    "ssh_key": spec.ssh_key,
                    "gpu_arch": spec.gpu_arch,
                    "label": spec.label,
                }
                for spec in pool.node_specs
            ],
            "gpu_topology": gpu_topology,
            "rock_dir": pool._rock_dir,
            "headroom_gb": pool._headroom_gb,
        }
        node.workerinput["_node_pool_topology"] = json.dumps(topology)
        # Inject the absolute session log path so workers write to the same file
        # as the master regardless of their working directory.
        node.workerinput["_session_log_path"] = getattr(self._config, "_session_log_path", None) or ""


def pytest_configure(config: pytest.Config) -> None:
    """Build NodePool and attach it to the pytest config object.

    LOCAL mode  (no ``--remote-node``): single NodeSpec for localhost.
    REMOTE mode (``--remote-node=PATH``): NodeSpec list from host.yaml.

    In both cases, GPU detection runs at this point.  The result is stored on
    ``config._node_pool`` for use by the ``node_pool`` fixture and by
    ``pytest_collection_modifyitems`` for xdist grouping.

    Skips ``NodePool`` construction when ``--no-gpu`` is active (no hardware
    needed) or when the worker is a secondary xdist worker (it receives the
    topology JSON from the master instead of re-detecting).
    """
    # Skip during collection-only or no-gpu mode
    if config.getoption("--no-gpu", default=False):
        config._node_pool = None  # type: ignore[attr-defined]
        return

    # xdist secondary workers reconstruct the pool from serialized data
    # injected by the master via pytest_configure_node; skip full detection.
    if hasattr(config, "workerinput"):
        _configure_worker_pool(config)
        return

    # Remove stale pending-tracker files from any crashed previous session.
    # Must run on the master before workers are spawned (the workerinput check
    # above ensures workers never reach this point).  See pending_tracker.py
    # for why monotonic-clock resets after reboot make normal expiry unreliable.
    from framework.nodes.pending_tracker import cleanup_session_start

    cleanup_session_start()

    rock_dir = _resolve_rock_dir(config)

    remote_node_path = config.getoption("--remote-node", default=None)
    headroom_gb = config.getoption("--vram-headroom-gb", default=2.0)

    if remote_node_path:
        node_specs = HostConfigLoader.load(remote_node_path)
        logger.info("NodePool: REMOTE mode — %d node(s) from %s", len(node_specs), remote_node_path)
    else:
        # Carry the --gpu-arch value into the local NodeSpec so that _detect_node
        # can filter the GPU pool to only the matching device.  This is needed on
        # machines with multiple heterogeneous GPUs (e.g. a dual-GPU runner hosting
        # both gfx1030 and gfx1201) where each CI job should see only its target GPU.
        _local_gpu_arch = config.getoption("--gpu-arch", default=None) or None
        node_specs = [NodeSpec(hostname="localhost", label="localhost", gpu_arch=_local_gpu_arch)]
        logger.info("NodePool: LOCAL mode — detecting GPUs on localhost (arch filter: %s)", _local_gpu_arch or "none")

    detector_override = None
    if config.getoption("--mock-gpu", default=False) or not remote_node_path:
        detector_override = getattr(config, "_gpu_detector", None)

    _cfg = getattr(config, "_framework_config", None)
    if _cfg is None:
        from framework.config.loader import load_config as _load_cfg  # pylint: disable=import-outside-toplevel

        _cfg = _load_cfg(config_path=config.getoption("--rocm-config", default=None))

    try:
        pool = NodePool(
            node_specs=node_specs,
            rock_dir=rock_dir,
            headroom_gb=headroom_gb,
            detect_timeout=60.0,
            artifact_dir=_cfg.framework.artifact_dir,
            detector_override=detector_override,
        )
    except Exception as exc:
        logger.warning("NodePool construction failed: %s — tests requiring GPUs will skip", exc)
        config._node_pool = None  # type: ignore[attr-defined]
        return

    config._node_pool = pool  # type: ignore[attr-defined]

    total = pool.total_gpu_slots()
    if total == 0:
        topo = pool.topology_summary() if hasattr(pool, "topology_summary") else "unavailable"
        pytest.exit(
            "\n[rocm-test] ERROR: All GPU detection methods (lspci, KFD sysfs, amd-smi) "
            f"returned 0 devices on all nodes. 0 slots available. Topology: {topo}\n"
            "  Common causes in containers:\n"
            "    1. GPU not passed through — verify container --device /dev/kfd --device /dev/dri flags\n"
            "    2. ROCm amdgpu driver not loaded on the host — check: lsmod | grep amdgpu\n"
            "    3. /sys/class/kfd sysfs not exposed inside the container namespace\n"
            "    4. amd-smi not found at <rock_dir>/bin/amd-smi — verify --rock-dir path\n"
            "    5. --gpu-arch filter mismatch — lspci reports arch='unknown'; only KFD/amd-smi\n"
            "       return real arch strings; if --gpu-arch is set, lspci-only detections are excluded\n"
            "  See diagnostic output above for raw lspci and KFD sysfs details.\n"
            "  Use --no-gpu to run without hardware.",
            returncode=3,
        )

    topo = pool.topology_summary()
    print(
        f"\n[rocm-test] GPU topology: {topo}. "
        f"Total slots: {total}. "
        f"{'Add -n ' + str(total) + ' for parallel execution.' if total > 1 else ''}"
    )

    # Register xdist master→worker topology passing only when xdist is available
    try:
        import xdist  # noqa: F401

        config.pluginmanager.register(_XdistTopologyPlugin(config), name="remote_node_xdist_topology")
        logger.debug("remote_node_plugin: registered xdist topology integration")
    except ImportError:
        pass


def _configure_worker_pool(config: pytest.Config) -> None:
    """Reconstruct NodePool on an xdist worker from master-serialized topology.

    The master serializes the pool topology **including the already-detected
    GPU list** as JSON in ``workerinput`` (injected via ``pytest_configure_node``).
    Workers rebuild the pool using the pre-detected GPU list — no SSH connections
    or ``lspci``/``amd-smi`` calls are made.  This prevents flaky per-worker
    re-detection from silently setting ``_node_pool = None`` and skipping tests.
    """
    import json

    from framework.gpu.detector import GpuInfo

    topology_json = config.workerinput.get("_node_pool_topology")  # type: ignore[attr-defined]
    if not topology_json:
        logger.warning("xdist worker: empty topology from master — GPU tests will skip on this worker")
        config._node_pool = None  # type: ignore[attr-defined]
        return

    try:
        topology = json.loads(topology_json)
    except (ValueError, TypeError) as exc:
        logger.warning("xdist worker: failed to parse topology JSON: %s — GPU tests will skip", exc)
        config._node_pool = None  # type: ignore[attr-defined]
        return

    # Rebuild NodeSpec list from serialized data
    node_specs = [
        NodeSpec(
            hostname=entry["hostname"],
            username=entry.get("username"),
            password=entry.get("password"),
            ssh_key=entry.get("ssh_key"),
            gpu_arch=entry.get("gpu_arch"),
            label=entry["label"],
        )
        for entry in topology.get("nodes", [])
    ]

    if not node_specs:
        logger.warning("xdist worker: no node specs in topology — GPU tests will skip")
        config._node_pool = None  # type: ignore[attr-defined]
        return

    # Deserialize pre-detected GPU list so workers skip re-detection entirely.
    raw_gpu_topology: dict = topology.get("gpu_topology", {})
    prefilled_gpus: dict[str, list[GpuInfo]] = {}
    for label, gpu_list in raw_gpu_topology.items():
        prefilled_gpus[label] = [
            GpuInfo(
                index=g["index"],
                arch=g["arch"],
                vram_mb=g["vram_mb"],
                numa_node=g.get("numa_node", -1),
            )
            for g in gpu_list
        ]

    rock_dir = topology.get("rock_dir")
    headroom_gb = topology.get("headroom_gb", 0.0)

    try:
        pool = NodePool(
            node_specs=node_specs,
            rock_dir=rock_dir,
            headroom_gb=headroom_gb,
            prefilled_gpus=prefilled_gpus or None,
        )
        config._node_pool = pool  # type: ignore[attr-defined]
        logger.info(
            "xdist worker: NodePool ready — %d node(s), %d GPU slot(s)",
            len(node_specs),
            pool.total_gpu_slots(),
        )
    except Exception as exc:
        logger.warning("xdist worker: NodePool reconstruction failed: %s — GPU tests will skip", exc)
        config._node_pool = None  # type: ignore[attr-defined]


def _cleanup_gpu_lock_files(lock_dir: str = "output/.gpu-locks") -> None:
    """Remove all GPU lock and metadata files from *lock_dir*.

    Called at session end (master process only) to leave a clean state.
    Stale lock files from crashed workers are already harmless (the OS releases
    flock() on process exit), but removing them prevents confusion when
    inspecting the lock directory between sessions.

    Args:
        lock_dir: Directory containing ``.lock`` and ``.info`` files.
    """
    import glob as _glob

    removed = 0
    for pattern in ("*.lock", "*.info", "*_pending.json", "*_pending.lock"):
        for path in _glob.glob(os.path.join(lock_dir, pattern)):
            try:
                os.remove(path)
                removed += 1
            except OSError:
                pass
    if removed:
        logger.info(
            "NodePool: removed %d GPU lock/metadata files from %s at session end",
            removed,
            lock_dir,
        )


def _write_session_summary(session: pytest.Session) -> None:
    """Append a SUMM line to session.log at the end of the master process.

    Reads the pytest terminal summary counters and writes one structured line
    so the session log is trivially grep-able for pass/fail totals.

    Args:
        session: The active pytest session (provides counts via terminalreporter).
    """
    try:
        from framework.logging.test_logger import _ts

        # _session_log_path is already resolved in pytest_configure — no load_config() needed.
        session_log = getattr(session.config, "_session_log_path", None)
        if not session_log:
            return

        tr = session.config.pluginmanager.getplugin("terminalreporter")
        if tr is None:
            return
        passed = len(tr.stats.get("passed", []))
        failed = len(tr.stats.get("failed", []))
        error = len(tr.stats.get("error", []))
        skipped = len(tr.stats.get("skipped", []))
        total = passed + failed + error + skipped
        line = f"SUMM  {_ts()} total={total} passed={passed} failed={failed}" f" error={error} skipped={skipped}\n"
        import pathlib as _pathlib

        with _pathlib.Path(session_log).open("a", encoding="utf-8") as _f:
            _f.write(line)
    except Exception:  # pylint: disable=broad-except  # nosec B110
        pass  # session summary is best-effort — never crash the test process


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Close SSH sessions, write session summary, and clean up GPU lock files."""
    pool: NodePool | None = getattr(session.config, "_node_pool", None)
    if pool is not None:
        pool.close_ssh_sessions()
        logger.info("NodePool: SSH sessions closed at session end")

    # Clean up lock files and write session summary on the master process only.
    if not hasattr(session.config, "workerinput"):
        _cleanup_gpu_lock_files()
        print("\n[rocm-test] GPU lock files cleaned up at session end.", flush=True)
        _write_session_summary(session)


# ---------------------------------------------------------------------------
# Private helpers — shared by target_executor, multi_gpu_fixture, multi_node_fixture
# ---------------------------------------------------------------------------


def _resolve_test_context(request, framework_config, config):
    """Extract all per-test configuration in one place.

    Returns a dict with all keys needed by the three fixture paths so that
    the marker/option reads are not duplicated across target_executor,
    multi_gpu_fixture, and multi_node_fixture.

    Returns:
        dict with keys: test_name, acquire_timeout, monitor_gpu,
        health_metrics, mon_metrics, mon_interval, mon_duration,
        log_path, session_log, rock_dir, gpu_count_marker,
        vram_required_gb, is_multi_gpu, is_multi_node.
    """
    test_name = request.node.name
    acquire_timeout = config.getoption("--gpu-acquire-timeout", default=30.0)
    monitor_gpu = config.getoption("--monitor-gpu", default=False)
    health_metrics = _resolve_health_metrics(config, framework_config)
    mon_metrics, mon_interval, mon_duration = _resolve_monitor_config(framework_config)
    log_path = executor_log_path(framework_config.framework.artifact_dir, test_name, request.node.nodeid)
    session_log = _resolve_session_log(config, framework_config)
    rock_dir = _resolve_rock_dir(config)
    gpu_count_marker = request.node.get_closest_marker("gpu_count")
    vram_marker = request.node.get_closest_marker("gpu_vram")
    vram_required_gb = float(vram_marker.args[0]) if vram_marker else 0.0
    return {
        "test_name": test_name,
        "acquire_timeout": acquire_timeout,
        "monitor_gpu": monitor_gpu,
        "health_metrics": health_metrics,
        "mon_metrics": mon_metrics,
        "mon_interval": mon_interval,
        "mon_duration": mon_duration,
        "log_path": log_path,
        "session_log": session_log,
        "rock_dir": rock_dir,
        "gpu_count_marker": gpu_count_marker,
        "vram_required_gb": vram_required_gb,
        "is_multi_gpu": request.node.get_closest_marker("hw.multi_gpu") is not None,
        "is_multi_node": request.node.get_closest_marker("e2e.multinode") is not None,
    }


def _compute_partition_hold_multi(node_pool: NodePool | None) -> MultiGpuSlots | None:
    """Return the node-wide GPU hold from ``NodePool.hold_node``, if any.

    ``compute_partition`` holds every GPU on the node until restore.
    ``target_executor`` reuses ``node_pool.node_hold`` instead of acquiring
    again (which would wait until restore and then time out).
    """
    if node_pool is None:
        return None
    return node_pool.node_hold


def _multi_from_hold(
    held: MultiGpuSlots, *, count: int | None = None, indices: list[int] | None = None
) -> MultiGpuSlots:
    """Slice the held node without releasing any GPU."""
    if indices is not None:
        by_idx = {slot.gpu_info.index: slot for slot in held.slots}
        missing = [i for i in indices if i not in by_idx]
        if missing:
            pytest.fail(
                f"compute_partition holds GPUs {sorted(by_idx)} on {held.node_spec.label}; "
                f"gpu_indices {indices} includes {missing} which are not on that node"
            )
        chosen = [by_idx[i] for i in indices]
        return MultiGpuSlots(slots=chosen, node_spec=held.node_spec)
    n = 1 if count is None else count
    if n > len(held.slots):
        pytest.fail(f"compute_partition holds {len(held.slots)} GPU(s) on {held.node_spec.label}; test requested {n}")
    return MultiGpuSlots(slots=list(held.slots[:n]), node_spec=held.node_spec)


def _held_multi_for_test(node_pool: NodePool | None, ctx: dict, request) -> MultiGpuSlots | None:
    """Reuse ``compute_partition`` slots for this test, or ``None`` when no hold."""
    held = _compute_partition_hold_multi(node_pool)
    if held is None:
        return None
    if ctx["is_multi_node"]:
        pytest.fail(
            "compute_partition holds every GPU on one node until restore; e2e.multinode cannot run in the same module"
        )
    gpu_idx_marker = request.node.get_closest_marker("gpu_indices")
    if gpu_idx_marker and gpu_idx_marker.args:
        raw_arg = gpu_idx_marker.args[0]
        if isinstance(raw_arg, int):
            pytest.fail(
                f"gpu_indices marker takes a list, not a bare int. Use @pytest.mark.gpu_indices([{raw_arg}]).",
                pytrace=False,
            )
        return _multi_from_hold(held, indices=list(raw_arg))
    if ctx["is_multi_gpu"]:
        count = resolve_gpu_count(
            gpu_count_from_marker(ctx["gpu_count_marker"], default=2),
            available=len(held.slots),
            default=2,
        )
        return _multi_from_hold(held, count=count)
    return _multi_from_hold(held, count=1)


def _acquire_single(node_pool, ctx):
    """Acquire a single GPU slot, translating errors to pytest outcomes.

    Args:
        node_pool: Active ``NodePool``.
        ctx:       Context dict from ``_resolve_test_context``.

    Returns:
        ``NodeSlot`` on success.

    Raises:
        pytest.skip: When slots are transiently unavailable.
        pytest.fail: When no GPUs are detected at all.
    """
    try:
        return node_pool.acquire_slot(
            vram_required_gb=ctx["vram_required_gb"],
            wait_timeout_secs=ctx["acquire_timeout"],
            test_id=ctx["test_name"],
        )
    except RuntimeError as exc:
        if node_pool.total_gpu_slots() == 0:
            pytest.fail(
                f"No GPUs detected on this platform — GPU driver or hardware missing. "
                f"Topology: {node_pool.topology_summary()}"
            )
        else:
            reason = "capability" if "VRAM requirement" in str(exc) else "transient"
            pytest.skip(f"TEST PLATFORM missing required GPUs ({reason}): {exc}")
    return None  # unreachable; satisfies type checker


def _acquire_multi_gpu(node_pool, ctx, count):
    """Acquire N GPUs from a single node, translating errors to pytest.skip.

    Args:
        node_pool: Active ``NodePool``.
        ctx:       Context dict from ``_resolve_test_context``.
        count:     Number of GPUs to acquire.

    Returns:
        ``MultiGpuSlots`` on success.

    Raises:
        pytest.skip: When fewer than *count* GPUs are available.
    """
    try:
        return node_pool.acquire_slots(
            count=count,
            vram_required_gb=ctx["vram_required_gb"],
            wait_timeout_secs=ctx["acquire_timeout"],
            test_id=ctx["test_name"],
        )
    except RuntimeError as exc:
        reason = "capability" if "VRAM requirement" in str(exc) else "transient"
        pytest.skip(f"TEST PLATFORM missing required GPUs ({reason}): {exc}")
    return None  # unreachable


def _setup_monitoring(ctx, framework_config, multi_slots_list, is_multi_node_shape):
    """Set up health snapshots and background monitors before the test body.

    Returns a tuple of (health_monitors, pre_health_maps, bg_monitors)
    that must be passed to ``_teardown_monitoring`` after the test body.

    Args:
        ctx:                Context dict from ``_resolve_test_context``.
        framework_config:   Session-scoped ``FrameworkConfig``.
        multi_slots_list:   ``list[MultiGpuSlots]`` — each element is one node's group.
        is_multi_node_shape: When True, uses per-node labels for background monitor log files.

    Returns:
        Tuple ``(health_monitors, pre_health_maps, bg_monitors)`` for teardown.
    """
    health_metrics = ctx["health_metrics"]
    monitor_gpu = ctx["monitor_gpu"]
    mon_metrics, mon_interval, mon_duration = ctx["mon_metrics"], ctx["mon_interval"], ctx["mon_duration"]
    test_name = ctx["test_name"]
    rock_dir = ctx["rock_dir"]

    node_mon_execs = [_monitoring_executor(multi.slots[0], rock_dir) for multi in multi_slots_list]

    # Pre-test health snapshots
    pre_health_maps: list[dict] = [{} for _ in multi_slots_list]
    health_monitors: list = []
    if health_metrics is not None:
        from framework.gpu.monitor import GpuMonitor  # pylint: disable=import-outside-toplevel

        for i, multi in enumerate(multi_slots_list):
            hm = GpuMonitor(executor=node_mon_execs[i], metrics=health_metrics)
            health_monitors.append(hm)
            for slot in multi.slots:
                pre = hm.snapshot(slot.gpu_info.index)
                pre_health_maps[i][slot.gpu_info.index] = pre
                logger.info("[pre-health] %s", hm.summary_line(pre, "pre"))

    # Background continuous monitor
    bg_monitors: list = []
    if monitor_gpu:
        from framework.gpu.monitor import GpuBackgroundMonitor  # pylint: disable=import-outside-toplevel

        for i, multi in enumerate(multi_slots_list):
            bgm = GpuBackgroundMonitor(
                executor=node_mon_execs[i],
                metrics=mon_metrics,
                interval_secs=mon_interval,
                duration_secs=mon_duration,
            )
            if is_multi_node_shape:
                node_label = multi.node_spec.label.replace(".", "_")
                log_suffix = f"{test_name}_{node_label}"
            else:
                log_suffix = test_name
            bgm.start(
                gpu_indices=[s.gpu_info.index for s in multi.slots],
                log_path=gpu_monitor_log_path(framework_config.framework.artifact_dir, log_suffix),
            )
            bg_monitors.append(bgm)

    return health_monitors, pre_health_maps, bg_monitors


def _teardown_monitoring(ctx, multi_slots_list, health_monitors, pre_health_maps, bg_monitors, elapsed):
    """Tear down monitors and log health deltas after the test body.

    Args:
        ctx:              Context dict from ``_resolve_test_context``.
        multi_slots_list: ``list[MultiGpuSlots]`` matching the list passed to ``_setup_monitoring``.
        health_monitors:  List returned by ``_setup_monitoring``.
        pre_health_maps:  List returned by ``_setup_monitoring``.
        bg_monitors:      List returned by ``_setup_monitoring``.
        elapsed:          Wall-clock seconds from test start to finish.
    """
    health_metrics = ctx["health_metrics"]

    for bgm in bg_monitors:
        bgm.stop()

    if health_metrics is not None and health_monitors:
        for i, multi in enumerate(multi_slots_list):
            hm = health_monitors[i]
            for slot in multi.slots:
                pre = pre_health_maps[i].get(slot.gpu_info.index)
                post = hm.snapshot(slot.gpu_info.index)
                logger.info("[post-health] %s", hm.summary_line(post, "post"))
                if pre is not None:
                    logger.info("[health-delta] %s", hm.delta_line(pre, post))


def _container_marker_opts(request, config) -> dict | None:
    """Return container run options from the marker and/or --container-mode, else None.

    ``@pytest.mark.container`` kwargs win; ``--container-mode`` supplies a default so
    every GPU test runs containerized. ``image``/``runtime`` fall back to the CLI opts.
    """
    marker = request.node.get_closest_marker("container")
    container_mode = config.getoption("--container-mode", default=False)
    if marker is None and not container_mode:
        return None
    opts = dict(marker.kwargs) if marker is not None else {}
    opts.setdefault("image", config.getoption("--container-image", default="rocm/pytorch:latest"))
    opts.setdefault("runtime", config.getoption("--container-runtime", default="docker"))
    return opts


def _start_container_wrappers(executors, gpu_index_lists, opts, pull_timeout=1800.0):
    """Wrap each acquired node executor in a started persistent ``ContainerExecutor``.

    ``gpu_index_lists[i]`` are the GPU ordinals acquired for ``executors[i]``; they are
    injected as ``ROCR_VISIBLE_DEVICES`` inside that container. The node executor is used
    as the container's host runner, so the container runs on the acquired node (local or
    SSH). ``pull_timeout`` bounds the (possibly slow) image pull. Returns the started
    wrappers, in the same order as *executors*.
    """
    from framework.executors.container_executor import ContainerExecutor  # pylint: disable=import-outside-toplevel

    wrappers = []
    for node_exec, indices in zip(executors, gpu_index_lists, strict=True):
        wrapper = ContainerExecutor(
            image=opts["image"],
            runtime=opts.get("runtime", "docker"),
            gpu_indices=list(indices),
            ipc=opts.get("ipc", ""),
            privileged=bool(opts.get("privileged", False)),
            extra_run_flags=opts.get("extra_run_flags", ""),
            host_executor=node_exec,
        )
        wrapper.start(pull_timeout=pull_timeout)
        wrappers.append(wrapper)
    return wrappers


def _acquire_and_yield(
    *,
    multi_list: list[MultiGpuSlots],
    ctx: dict,
    framework_config,
    config,
    node_pool: NodePool,
    is_multi_node: bool,
    container_opts: dict | None = None,
    release_on_exit: bool = True,
    unmask_gpus: bool = False,
):
    """Shared generator: set up monitoring, yield NodeExecutorGroup, tear down.

    Normalises the single-slot and multi-slot shapes into a uniform list so the
    try/finally block is written exactly once. Callers supply the acquired
    ``MultiGpuSlots`` list and the resolved context dict.

    Args:
        multi_list: One or more acquired ``MultiGpuSlots`` (single-GPU callers pass a
            one-element list; multi-node callers pass one slot per node).
        ctx: Resolved test context from ``_resolve_test_context()``. Required keys:
            ``test_name`` (str), ``log_path`` (str), ``session_log`` (str),
            ``rock_dir`` (str), plus monitoring keys consumed by ``_setup_monitoring``.
        framework_config: Session-scoped ``FrameworkConfig``.
        config: ``pytest.Config`` (for drain/monitoring options).
        node_pool: Active ``NodePool`` used to release slots in the finally block.
        is_multi_node: ``True`` for ``e2e.multinode`` shapes (one executor per node);
            ``False`` for single-node multi-GPU shapes.
        release_on_exit: When False, leave the slots held (``compute_partition``
            owns them until it restores the original mode).
        unmask_gpus: When True, yield an executor with no ``ROCR_VISIBLE_DEVICES``
            so tests see the live topology after ``compute_partition.set``.
    """
    import time as _time  # pylint: disable=import-outside-toplevel

    test_name = ctx["test_name"]
    log_path = ctx["log_path"]
    session_log = ctx["session_log"]
    rock_dir = ctx["rock_dir"]

    for multi in multi_list:
        multi._log_path = log_path
        multi._session_log_path = session_log
        _console_multi_acquired(node_pool, multi, test_name, session_log)
    _write_session_separator(session_log, test_name, "START")

    # Set up inside the try: the slots are already held, so a failure here — an image
    # pull on a node without a container runtime, say — must still reach the release
    # below. Raising before it strands the slots for the rest of the session, and every
    # later GPU test then waits out its acquisition timeout and skips.
    health_monitors: list = []
    pre_health_maps: list = []
    bg_monitors: list = []
    executors: list = []
    container_wrappers: list = []
    _t = _time.monotonic()
    try:
        health_monitors, pre_health_maps, bg_monitors = _setup_monitoring(
            ctx, framework_config, multi_list, is_multi_node_shape=is_multi_node
        )
        if unmask_gpus:
            executors = [
                m.make_unmasked_executor(test_id=test_name, log_path=log_path, session_log_path=session_log)
                for m in multi_list
            ]
        else:
            executors = [
                m.make_executor(test_id=test_name, log_path=log_path, session_log_path=session_log) for m in multi_list
            ]
        # @pytest.mark.container (single-node only): run every command inside a persistent
        # container on the acquired node, with the acquired GPU indices injected.
        if container_opts and not is_multi_node:
            index_lists = [[] for _ in multi_list] if unmask_gpus else [m.gpu_indices for m in multi_list]
            container_wrappers = _start_container_wrappers(
                executors,
                index_lists,
                container_opts,
                pull_timeout=float(framework_config.therock.build_timeout_secs),
            )
        yield NodeExecutorGroup(container_wrappers or executors)
    finally:
        elapsed = _time.monotonic() - _t
        try:
            for _wrapper in container_wrappers:
                _wrapper.stop()
            _teardown_monitoring(ctx, multi_list, health_monitors, pre_health_maps, bg_monitors, elapsed)
            for _exec in executors:
                if getattr(_exec, "test_logger", None) is not None:
                    _exec.test_logger.close()
            _write_session_separator(session_log, test_name, "END", elapsed)
            if release_on_exit:
                all_indices = [s.gpu_info.index for m in multi_list for s in m.slots]
                _drain_gpu_slots(config, rock_dir, all_indices)
        finally:
            # A teardown step that raises (e.g. a container stop) must not strand the slots.
            # compute_partition holds every GPU until restore; do not release those.
            if release_on_exit:
                for multi in multi_list:
                    node_pool.release_multi(multi)
                    _console_multi_released(node_pool, multi, test_name, elapsed, session_log)


# ---------------------------------------------------------------------------
# Manual GPU allocator — explicit per-index acquisition from test code
# ---------------------------------------------------------------------------


class _ManualGpuAllocator:
    """Test-controlled GPU allocator that acquires specific GPU indices on demand.

    Unlike ``target_executor`` (automatic NUMA best-fit), this lets the test author
    choose which GPU to use and when to release it.  Backed by the same ``NodePool``
    and ``GpuFileLock`` infrastructure — cross-process exclusivity is maintained.
    Leaked acquisitions are detected in teardown and surfaced as ``pytest.fail``.

    Intended use cases: benchmark pinning, per-GPU diagnostics, ISV workflows.
    """

    def __init__(self, node_pool, no_gpu: bool, config, framework_config, request) -> None:
        self._pool = node_pool
        self._no_gpu = no_gpu
        self._config = config
        self._fc = framework_config
        self._request = request
        self._held: list[tuple[NodeSlot, NodeExecutorGroup, float]] = []
        self._session_log = _resolve_session_log(config, framework_config)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def available_gpus(self):
        """All ``GpuInfo`` objects in the detected pool (read-only snapshot).

        In ``--no-gpu`` mode returns two synthetic GPUs (index 0 and 1,
        arch ``gfx942``, 32 GB) so test logic can be exercised without hardware.
        """
        if self._no_gpu:
            from framework.gpu.detector import GpuInfo  # pylint: disable=import-outside-toplevel

            return [GpuInfo(0, "gfx942", 32768, 0), GpuInfo(1, "gfx942", 32768, 0)]
        return [gpu for alloc in self._pool._allocators.values() for gpu in alloc._pool]

    # ------------------------------------------------------------------
    # Explicit acquire / release
    # ------------------------------------------------------------------

    def acquire(self, gpu_index: int, test_id: str = "") -> NodeExecutorGroup:
        """Acquire a specific GPU and return an executor group for it.

        Blocks up to ``--gpu-acquire-timeout`` seconds (default 180 s) waiting
        for the GPU to become free.  In ``--no-gpu`` mode, returns a
        ``NodeExecutorGroup`` backed by a ``DryRunExecutor`` immediately.

        Args:
            gpu_index: Exact GPU index to acquire.
            test_id:   Optional label for the GPU lock metadata file.
                       Defaults to the current test node name.

        Returns:
            ``NodeExecutorGroup`` ready for ``.run()`` calls on the pinned GPU.

        Raises:
            pytest.skip: If the GPU is unavailable within the timeout.
        """
        if self._no_gpu:
            from framework.executors.dry_run_executor import DryRunExecutor  # pylint: disable=import-outside-toplevel

            group = NodeExecutorGroup([DryRunExecutor()])
            return group

        if _compute_partition_hold_multi(self._pool) is not None:
            pytest.fail("manual_gpu_allocator cannot acquire a GPU while compute_partition holds every GPU on the node")

        effective_id = test_id or self._request.node.name
        timeout = self._config.getoption("--gpu-acquire-timeout", default=180.0)
        try:
            slot = self._pool.acquire_specific_slot(
                gpu_index=gpu_index,
                wait_timeout_secs=timeout,
                test_id=effective_id,
            )
        except (RuntimeError, ValueError) as exc:
            pytest.skip(f"manual_gpu_allocator: GPU index {gpu_index} unavailable: {exc}")

        import time as _time  # pylint: disable=import-outside-toplevel

        log_path = executor_log_path(self._fc.framework.artifact_dir, effective_id, self._request.node.nodeid)
        executor = slot.make_executor(test_id=effective_id, log_path=log_path, session_log_path=self._session_log)
        group = NodeExecutorGroup([executor])
        self._held.append((slot, group, _time.monotonic()))
        _console_slot_acquired(self._pool, slot, effective_id, self._session_log)
        return group

    def release(self, group: NodeExecutorGroup) -> None:
        """Release a GPU previously acquired via ``acquire()``.

        A no-op in ``--no-gpu`` mode.  Silently ignores ``group`` objects that
        are not currently held (e.g., double-release).

        Args:
            group: ``NodeExecutorGroup`` returned by a previous ``acquire()`` call.
        """
        if self._no_gpu:
            return
        import time as _time  # pylint: disable=import-outside-toplevel

        for slot, held_group, start_time in list(self._held):
            if held_group is group:
                elapsed = _time.monotonic() - start_time
                _console_slot_released(self._pool, slot, self._request.node.name, elapsed, self._session_log)
                _exec = next(iter(group))
                if getattr(_exec, "test_logger", None) is not None:
                    _exec.test_logger.close()  # type: ignore[attr-defined]
                self._pool.release([slot])
                self._held.remove((slot, held_group, start_time))
                return

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    @contextmanager
    def pin(self, gpu_index: int, test_id: str = ""):
        """Context manager that acquires *gpu_index* on enter and releases on exit.

        Usage::

            with manual_gpu_allocator.pin(0) as executor:
                result = executor.run("rocm-smi --showmeminfo vram")
                assert result.ok

        Args:
            gpu_index: Exact GPU index to acquire.
            test_id:   Optional label for the GPU lock metadata file.

        Yields:
            ``NodeExecutorGroup`` for the pinned GPU.
        """
        group = self.acquire(gpu_index, test_id)
        try:
            yield group
        finally:
            self.release(group)

    # ------------------------------------------------------------------
    # Teardown
    # ------------------------------------------------------------------

    def _cleanup(self) -> None:
        """Fixture teardown: release leaked slots and fail the test.

        Called by the ``manual_gpu_allocator`` fixture after the test body.
        If the test acquired GPUs and did not release them, this method
        releases them and calls ``pytest.fail`` so the leak surfaces as a
        test failure in CI rather than silently blocking the next test.
        """
        if not self._held:
            return
        leaked = [slot.gpu_label for slot, _, _st in self._held]
        for slot, group, _st in self._held:
            _exec = next(iter(group))
            if getattr(_exec, "test_logger", None) is not None:
                _exec.test_logger.close()  # type: ignore[attr-defined]
            self._pool.release([slot])
        self._held.clear()
        pytest.fail(
            f"manual_gpu_allocator: test finished without releasing GPU slot(s): {leaked}. "
            "Call .release(group) or use .pin() as a context manager."
        )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def node_pool(request) -> NodePool | None:
    """Session-scoped ``NodePool`` — single source of truth for GPU slots.

    Returns the pool built by ``pytest_configure``.  ``None`` when ``--no-gpu``
    is active (no hardware session).

    Returns:
        ``NodePool`` or ``None``.
    """
    return getattr(request.config, "_node_pool", None)


@pytest.fixture(scope="session")
def cmake_executor(node_pool: NodePool | None):
    """Session-scoped ``SshExecutor`` for the first remote node, or ``None`` in local mode.

    Build fixtures pass this to ``cmake_build()`` so cmake runs on the remote host.
    Falls back to ``None`` (local ``subprocess.run()``) when ``--remote-node`` is absent.
    """
    if node_pool is None:
        return None
    if not node_pool._ssh_sessions:
        return None
    for spec in node_pool.node_specs:
        ssh = node_pool._ssh_sessions.get(spec.label)
        if ssh is not None:
            return ssh
    return None


@pytest.fixture
def manual_gpu_allocator(request, framework_config, node_pool):
    """Explicit per-index GPU allocator fixture for benchmark and diagnostic tests.

    Use instead of ``target_executor`` when the test must control which exact GPU
    index is used (benchmark pinning, per-GPU diagnostics, ISV workflows).

    In ``--no-gpu`` mode all ``acquire()`` calls return a ``DryRunExecutor`` group.
    Teardown detects leaked acquisitions and surfaces them as ``pytest.fail``.

    Usage (context manager)::

        def test_benchmark_gpu0(manual_gpu_allocator):
            with manual_gpu_allocator.pin(gpu_index=0) as executor:
                result = executor.run("./benchmark --warmup 3 --iterations 10")
                assert result.ok

    Yields:
        ``_ManualGpuAllocator`` with ``.acquire(N)``, ``.release(group)``,
        ``.pin(N)`` (context manager), and ``.available_gpus`` (read-only list).
    """
    config = request.config
    no_gpu = config.getoption("--no-gpu", default=False)
    alloc = _ManualGpuAllocator(
        node_pool=node_pool,
        no_gpu=no_gpu,
        config=config,
        framework_config=framework_config,
        request=request,
    )
    yield alloc
    alloc._cleanup()


@pytest.fixture
def target_executor(request, framework_config, node_pool):  # noqa: C901
    """Unified GPU test fixture: location- and topology-transparent executor.

    Reads the test's ``hw.*`` and ``e2e.*`` markers to dispatch automatically:

    +------------------------------+--------------------------------------------+
    | Marker combination           | Slots acquired / executor yielded          |
    +==============================+============================================+
    | ``hw.gpu`` (default)         | 1 GPU slot → NodeExecutorGroup(1 executor) |
    +------------------------------+--------------------------------------------+
    | ``hw.multi_gpu``             | N GPU slots (same node, gpu_count marker)  |
    |   + ``gpu_count(N)``         | → NodeExecutorGroup(1 multi-index executor)|
    +------------------------------+--------------------------------------------+
    | ``e2e.multinode``            | N GPUs x each node (gpu_count marker)      |
    |   + ``gpu_count(N)``         | → NodeExecutorGroup(1 executor per node)   |
    +------------------------------+--------------------------------------------+
    | ``--no-gpu``                 | No hardware → NodeExecutorGroup(DryRun)    |
    +------------------------------+--------------------------------------------+
    | ``--container-mode``         | No NodePool → NodeExecutorGroup(Container) |
    +------------------------------+--------------------------------------------+

    The yielded ``NodeExecutorGroup`` has a uniform API across all modes:
        - ``.run(cmd)``           — delegates to the first (or only) executor.
        - ``for e in group``      — iterates all executors (multi-node).
        - ``.count``              — number of executors (1 for single/multi-GPU).

    Markers read:
        ``@pytest.mark.hw.multi_gpu``  — acquire N GPUs from one node.
        ``@pytest.mark.e2e.multinode`` — acquire GPUs from every node in fleet.
        ``@pytest.mark.gpu_count(N)``  — number of GPUs (default 2 for multi-GPU,
                                         1 per node for multi-node).
        ``@pytest.mark.gpu_vram(N)``   — minimum VRAM in GB per GPU.

    Yields:
        ``NodeExecutorGroup`` ready for ``.run()`` calls.

    Example — single GPU::

        @pytest.mark.hw.gpu
        @pytest.mark.ci.nightly
        @pytest.mark.layer.runtime
        @pytest.mark.runtime.fast
        def test_hip_device_count(target_executor):
            result = target_executor.run("rocm-smi --showid")
            assert result.ok

    Example — multi-GPU same node::

        @pytest.mark.hw.multi_gpu
        @pytest.mark.gpu_count(2)
        @pytest.mark.ci.nightly
        @pytest.mark.layer.math_lib
        @pytest.mark.runtime.medium
        def test_rccl_allreduce(target_executor):
            result = target_executor.run("python3 allreduce.py")
            assert result.ok

    Example — multi-node::

        @pytest.mark.e2e.multinode
        @pytest.mark.gpu_count(1)
        @pytest.mark.ci.nightly
        @pytest.mark.layer.math_lib
        @pytest.mark.runtime.medium
        def test_rccl_multinode(target_executor):
            for exec_ in target_executor:
                exec_.run("torchrun --nproc_per_node=1 allreduce.py")
    """
    import time as _time

    config = request.config

    # --no-gpu: synthetic executor, no hardware needed
    if config.getoption("--no-gpu", default=False):
        from framework.executors.dry_run_executor import DryRunExecutor

        yield NodeExecutorGroup([DryRunExecutor()])
        return

    # --container-mode without a NodePool: legacy bare one-shot container fallback.
    # With a NodePool it flows through the normal acquisition path below instead.
    if config.getoption("--container-mode", default=False) and node_pool is None:
        from framework.executors.container_executor import ContainerExecutor

        image = config.getoption("--container-image", default="rocm/pytorch:latest")
        runtime = config.getoption("--container-runtime", default="docker")
        yield NodeExecutorGroup([ContainerExecutor(image=image, runtime=runtime)])
        return

    # GPU slot acquisition via NodePool
    if node_pool is None:
        pytest.fail(
            "target_executor: NodePool initialisation failed — GPU detection error or driver fault. Check session logs."
        )
        return

    ctx = _resolve_test_context(request, framework_config, config)
    test_name = ctx["test_name"]
    log_path = ctx["log_path"]
    session_log = ctx["session_log"]
    rock_dir = ctx["rock_dir"]
    gpu_count_marker = ctx["gpu_count_marker"]

    # @pytest.mark.container: when present, single-node paths run every command inside a
    # persistent container on the acquired node (see _start_container_wrappers).
    container_opts = _container_marker_opts(request, config)

    # compute_partition already holds every GPU on the node. Reuse those slots so
    # this test does not wait on a lock the module fixture will only drop at restore.
    held_multi = _held_multi_for_test(node_pool, ctx, request)
    if held_multi is not None:
        yield from _acquire_and_yield(
            multi_list=[held_multi],
            ctx=ctx,
            framework_config=framework_config,
            config=config,
            node_pool=node_pool,
            is_multi_node=False,
            container_opts=container_opts,
            release_on_exit=False,
            unmask_gpus=True,
        )
        return

    # -------------------------------------------------------------------------
    # gpu_indices path: acquire exactly the listed GPU indices
    # -------------------------------------------------------------------------
    gpu_idx_marker = request.node.get_closest_marker("gpu_indices")
    if gpu_idx_marker and gpu_idx_marker.args:
        raw_arg = gpu_idx_marker.args[0]
        if isinstance(raw_arg, int):
            pytest.fail(
                f"gpu_indices marker takes a list, not a bare int. Use @pytest.mark.gpu_indices([{raw_arg}]).",
                pytrace=False,
            )
        indices: list[int] = list(raw_arg)
        if ctx.get("vram_required_gb", 0) > 0:
            logger.warning(
                "gpu_vram(%s) is ignored when gpu_indices is set — VRAM is not checked for pinned indices.",
                ctx["vram_required_gb"],
            )
        try:
            if len(indices) == 1:
                slot = node_pool.acquire_specific_slot(
                    gpu_index=indices[0],
                    wait_timeout_secs=ctx["acquire_timeout"],
                    test_id=test_name,
                )
                multi = MultiGpuSlots(slots=[slot], node_spec=slot.node_spec)
            else:
                multi = node_pool.acquire_specific_slots(
                    gpu_indices=indices,
                    wait_timeout_secs=ctx["acquire_timeout"],
                    test_id=test_name,
                )
        except ValueError as exc:
            pytest.skip(f"TEST PLATFORM: GPU indices {indices} not available on a single node: {exc}")
            return
        except RuntimeError as exc:
            pytest.skip(f"TEST PLATFORM: GPU indices {indices} timed out waiting for acquisition: {exc}")
            return
        yield from _acquire_and_yield(
            multi_list=[multi],
            ctx=ctx,
            framework_config=framework_config,
            config=config,
            node_pool=node_pool,
            is_multi_node=False,
            container_opts=container_opts,
        )
        return

    # -------------------------------------------------------------------------
    # Multi-node path: acquire GPUs from every node in the fleet
    # -------------------------------------------------------------------------
    if ctx["is_multi_node"]:
        if len(node_pool.node_specs) < 2:
            pytest.skip(
                "target_executor: e2e.multinode requires --remote-node with 2+ nodes "
                f"(currently {len(node_pool.node_specs)} node(s) in pool)"
            )
            return

        gpu_count_per_node = gpu_count_from_marker(gpu_count_marker, default=1)

        try:
            multi_list: list[MultiGpuSlots] = node_pool.acquire_multi_node(
                gpu_count_per_node=gpu_count_per_node,
                vram_required_gb=ctx["vram_required_gb"],
                wait_timeout_secs=ctx["acquire_timeout"],
                test_id=test_name,
            )
        except RuntimeError as exc:
            reason = "capability" if "VRAM requirement" in str(exc) else "transient"
            pytest.skip(f"TEST PLATFORM missing required GPUs ({reason}): {exc}")
            return

        yield from _acquire_and_yield(
            multi_list=multi_list,
            ctx=ctx,
            framework_config=framework_config,
            config=config,
            node_pool=node_pool,
            is_multi_node=True,
            container_opts=container_opts,
        )
        return

    # -------------------------------------------------------------------------
    # Multi-GPU same-node path: acquire N GPUs from one node
    # -------------------------------------------------------------------------
    if ctx["is_multi_gpu"]:
        count = resolve_gpu_count(
            gpu_count_from_marker(gpu_count_marker, default=2),
            available=node_pool.max_gpus_per_node(),
            default=2,
        )
        multi = _acquire_multi_gpu(node_pool, ctx, count)
        yield from _acquire_and_yield(
            multi_list=[multi],
            ctx=ctx,
            framework_config=framework_config,
            config=config,
            node_pool=node_pool,
            is_multi_node=False,
            container_opts=container_opts,
        )
        return

    # -------------------------------------------------------------------------
    # Single-GPU path (hw.gpu — default)
    # -------------------------------------------------------------------------
    slot = _acquire_single(node_pool, ctx)
    _console_slot_acquired(node_pool, slot, test_name, session_log)
    _write_session_separator(session_log, test_name, "START")

    # Wrap slot as a single-item MultiGpuSlots for unified monitoring API
    from framework.nodes.node_pool import MultiGpuSlots as _MultiGpuSlots  # pylint: disable=import-outside-toplevel

    slot_as_multi = _MultiGpuSlots(slots=[slot], node_spec=slot.node_spec)
    # The slot is already held: set up inside the try so a failure here still releases it.
    health_monitors: list = []
    pre_health_maps: list = []
    bg_monitors: list = []
    _single_exec = None
    _container_wrappers: list = []
    _t = _time.monotonic()
    try:
        health_monitors, pre_health_maps, bg_monitors = _setup_monitoring(
            ctx, framework_config, [slot_as_multi], is_multi_node_shape=False
        )
        _single_exec = slot.make_executor(test_id=test_name, log_path=log_path, session_log_path=session_log)
        # @pytest.mark.container: run every command inside a persistent container on this
        # node, with the acquired GPU index injected as ROCR_VISIBLE_DEVICES.
        if container_opts:
            _container_wrappers = _start_container_wrappers(
                [_single_exec],
                [[slot.gpu_info.index]],
                container_opts,
                pull_timeout=float(framework_config.therock.build_timeout_secs),
            )
        yield NodeExecutorGroup(_container_wrappers or [_single_exec])
    finally:
        elapsed = _time.monotonic() - _t
        try:
            for _wrapper in _container_wrappers:
                _wrapper.stop()
            _teardown_monitoring(ctx, [slot_as_multi], health_monitors, pre_health_maps, bg_monitors, elapsed)
            if getattr(_single_exec, "test_logger", None) is not None:
                _single_exec.test_logger.close()
            _write_session_separator(session_log, test_name, "END", elapsed)
            _drain_gpu_slots(config, rock_dir, [slot.gpu_info.index])
        finally:
            # A teardown step that raises (e.g. a container stop) must not strand the slot.
            node_pool.release([slot])
            _console_slot_released(node_pool, slot, test_name, elapsed, session_log)


@pytest.fixture
def multi_gpu_fixture(request, framework_config, node_pool):
    """N GPUs from ONE node — yields a ready executor (explicit alternative to target_executor).

    Prefer ``target_executor`` with ``@pytest.mark.hw.multi_gpu`` for new tests.
    Use ``multi_gpu_fixture`` when the test must declare multi-GPU acquisition
    explicitly (e.g., parametrized tests that switch between single and multi-GPU).

    Acquires ``@pytest.mark.gpu_count(N)`` GPUs (default 2) from a single node
    and yields a ``NodeExecutorGroup`` wrapping one executor with all GPU
    indices in ``ROCR_VISIBLE_DEVICES``.  Releases all slots on teardown.

    Markers read:
        ``@pytest.mark.gpu_count(N)`` — GPUs to allocate (default 2).

    Skips:
        When ``--no-gpu`` is active or fewer than N GPUs are available.

    Yields:
        ``NodeExecutorGroup`` — call ``.run(cmd)`` directly; no ``.make_executor()`` needed.

    Example::

        @pytest.mark.hw.multi_gpu
        @pytest.mark.ci.nightly
        @pytest.mark.layer.math_lib
        @pytest.mark.e2e.stack
        @pytest.mark.runtime.medium
        @pytest.mark.gpu_count(4)
        def test_rccl_allreduce(multi_gpu_fixture):
            result = multi_gpu_fixture.run("python3 rccl_allreduce.py")
            assert result.ok
    """

    config = request.config

    if config.getoption("--no-gpu", default=False):
        pytest.skip("multi_gpu_fixture: skipped — --no-gpu is active")
        return

    if node_pool is None:
        pytest.fail(
            "multi_gpu_fixture: NodePool initialisation failed — GPU detection error"
            " or driver fault. Check session logs."
        )
        return

    ctx = _resolve_test_context(request, framework_config, config)
    gpu_count_marker = ctx["gpu_count_marker"]
    count = resolve_gpu_count(
        gpu_count_from_marker(gpu_count_marker, default=2),
        available=node_pool.max_gpus_per_node(),
        default=2,
    )

    held = _compute_partition_hold_multi(node_pool)
    multi = _multi_from_hold(held, count=count) if held is not None else _acquire_multi_gpu(node_pool, ctx, count)
    yield from _acquire_and_yield(
        multi_list=[multi],
        ctx=ctx,
        framework_config=framework_config,
        config=config,
        node_pool=node_pool,
        is_multi_node=False,
        container_opts=_container_marker_opts(request, config),
        release_on_exit=held is None,
        unmask_gpus=held is not None,
    )


@pytest.fixture
def multi_node_fixture(request, framework_config, node_pool):
    """GPU slots from EACH node — yields a ready executor group (explicit alternative).

    Prefer ``target_executor`` with ``@pytest.mark.e2e.multinode`` for new tests.
    Use ``multi_node_fixture`` when the test needs to be explicit about multi-node
    acquisition.

    Acquires ``@pytest.mark.gpu_count(N)`` GPUs from every node in the fleet
    simultaneously and yields a ``NodeExecutorGroup`` (one executor per node).
    Releases all slots on teardown.

    Markers read:
        ``@pytest.mark.gpu_count(N)`` — GPUs per node (default 1).

    Skips:
        When ``--no-gpu`` is active or ``--remote-node`` is not specified
        (multi-node requires at least two nodes).

    Yields:
        ``NodeExecutorGroup`` — iterate with ``for exec_ in multi_node_fixture``
        to dispatch commands per node.  Call ``.count`` for the node count.

    Example::

        @pytest.mark.hw.multi_gpu
        @pytest.mark.ci.nightly
        @pytest.mark.layer.math_lib
        @pytest.mark.e2e.multinode
        @pytest.mark.runtime.medium
        @pytest.mark.gpu_count(2)
        def test_rccl_multinode(multi_node_fixture):
            for exec_ in multi_node_fixture:
                result = exec_.run("torchrun --nproc_per_node=2 allreduce.py")
                assert result.ok
    """

    config = request.config

    if config.getoption("--no-gpu", default=False):
        pytest.skip("multi_node_fixture: skipped — --no-gpu is active")
        return

    if node_pool is None:
        pytest.fail(
            "multi_node_fixture: NodePool initialisation failed — GPU detection error"
            " or driver fault. Check session logs."
        )
        return

    if _compute_partition_hold_multi(node_pool) is not None:
        pytest.fail(
            "compute_partition holds every GPU on one node until restore; "
            "multi_node_fixture cannot run in the same module"
        )

    if len(node_pool.node_specs) < 2:
        pytest.skip("multi_node_fixture: requires --remote-node with 2+ nodes " "(currently only one node in the pool)")
        return

    ctx = _resolve_test_context(request, framework_config, config)
    gpu_count_marker = ctx["gpu_count_marker"]
    gpu_count_per_node = gpu_count_from_marker(gpu_count_marker, default=1)

    try:
        multi_list: list[MultiGpuSlots] = node_pool.acquire_multi_node(
            gpu_count_per_node=gpu_count_per_node,
            wait_timeout_secs=ctx["acquire_timeout"],
            test_id=ctx["test_name"],
        )
    except RuntimeError as exc:
        pytest.skip(f"multi_node_fixture: {exc}")
        return

    yield from _acquire_and_yield(
        multi_list=multi_list,
        ctx=ctx,
        framework_config=framework_config,
        config=config,
        node_pool=node_pool,
        is_multi_node=True,
        container_opts=_container_marker_opts(request, config),
    )

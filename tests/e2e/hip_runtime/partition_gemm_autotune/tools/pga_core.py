# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Shared pieces of the partition GEMM autotune driver: bounded runs, device listing, JSON."""

from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys

PASS = 0
FAIL = 1
PRECONDITION = 2

ATOL = 2e-2
RTOL = 2e-2
SEED = 1234
KILL_GRACE = 20
DRIVER = str(Path(__file__).with_name("driver.py"))

# Variables that pick a tuning or kernel cache. Workloads that must not tune clear them.
TUNING_ENV = (
    "PYTORCH_TUNABLEOP_FILENAME",
    "PYTORCH_TUNABLEOP_ENABLED",
    "PYTORCH_TUNABLEOP_TUNING",
    "HIPBLASLT_TUNING_FILE",
    "HIPBLASLT_TUNING_OVERRIDE_FILE",
    "TRITON_CACHE_DIR",
    "TORCHINDUCTOR_CACHE_DIR",
    "TORCHINDUCTOR_MAX_AUTOTUNE",
    "TORCHINDUCTOR_MAX_AUTOTUNE_GEMM",
    "TORCHINDUCTOR_MAX_AUTOTUNE_POINTWISE",
    "TORCHINDUCTOR_COORDINATE_DESCENT_TUNING",
)

# One row per HIP device, as PyTorch reports it. `dev` ids above 31 are not a PCI device number, so they map to 0.
PROBE_SCRIPT = r"""
import json, torch

rows = []
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    dev = int(getattr(p, "pci_device_id", 0) or 0)
    if dev > 31:
        dev = 0
    rows.append({
        "index": i,
        "pci": int(getattr(p, "pci_bus_id", 0) or 0),
        "domain": int(getattr(p, "pci_domain_id", 0) or 0),
        "dev": dev,
        "cu": getattr(p, "multi_processor_count", None),
        "mem": int(getattr(p, "total_memory", 0)),
        "name": p.name,
    })
print(json.dumps(rows))
"""


class PreconditionError(Exception):
    """The node cannot run the check, which is different from the product failing it."""


def install_signal_handlers() -> None:
    """Turn termination signals into SystemExit so finally blocks kill the workers."""

    def _handler(signum, _frame):
        raise SystemExit(128 + signum)

    for name in ("SIGTERM", "SIGINT", "SIGHUP"):
        number = getattr(signal, name, None)
        if number is not None:
            signal.signal(number, _handler)


def child_env(hip: int | None = None, extra: dict | None = None, clear: tuple = ()) -> dict:
    """Environment for a worker. A stale GPU mask would hide slices created by a mode switch."""
    # Pinning one slice per worker is the point of these tests, as in test_partition_fault_isolation.
    env = dict(os.environ)
    env.pop("ROCR_VISIBLE_DEVICES", None)
    env.pop("HIP_VISIBLE_DEVICES", None)
    for name in clear:
        env.pop(name, None)
    if hip is not None:
        env["HIP_VISIBLE_DEVICES"] = str(hip)
    env.update(extra or {})
    return env


def worker_argv(*args: str) -> list[str]:
    """Command line that runs one driver subcommand with this interpreter."""
    return [sys.executable, DRIVER, *args]


def kill_group(proc: subprocess.Popen, grace: float = KILL_GRACE) -> None:
    """Stop a worker and its children: TERM first, KILL after the grace period."""
    if proc.poll() is not None:
        return
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 10.0)):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def launch(argv: list[str], env: dict, cwd: Path, log: Path) -> subprocess.Popen:
    """Start a worker in its own process group, output to ``log``."""
    with open(log, "wb") as handle:
        return subprocess.Popen(argv, env=env, cwd=cwd, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)


def wait_for(proc: subprocess.Popen, timeout: float) -> int:
    """Return the worker's exit code; 124 and a group kill when it runs past ``timeout``."""
    try:
        return proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_group(proc)
        return 124


def run_bounded(argv: list[str], env: dict, cwd: Path, timeout: float, log: Path | None = None) -> int:
    """Run one worker to completion, or kill it after ``timeout`` seconds."""
    if log is None:
        proc = subprocess.Popen(argv, env=env, cwd=cwd, start_new_session=True)
    else:
        proc = launch(argv, env, cwd, log)
    return wait_for(proc, timeout)


def list_devices(hip: int | None = None) -> list[dict]:
    """HIP devices as PyTorch sees them. ``hip`` limits the view to one device."""
    done = subprocess.run(
        [sys.executable, "-c", PROBE_SCRIPT],
        env=child_env(hip),
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if done.returncode != 0:
        raise PreconditionError(f"could not list HIP devices: {(done.stderr or done.stdout)[-500:]}")
    try:
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise PreconditionError(f"device listing was not JSON: {done.stdout[-300:]}") from exc


def privileged(argv: list[str]) -> list[str]:
    """Run ``argv`` as root: directly when already root, otherwise through ``sudo -n``."""
    return argv if os.geteuid() == 0 else ["sudo", "-n", *argv]


def capture_dmesg(path: Path) -> None:
    """Write the kernel log to ``path``."""
    done = subprocess.run(privileged(["dmesg"]), capture_output=True, text=True, timeout=120, check=False)
    if done.returncode != 0:
        raise PreconditionError(f"could not read dmesg (needs root or passwordless sudo): {done.stderr[-300:]}")
    path.write_text(done.stdout, encoding="utf-8", errors="replace")


def write_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def emit(art: Path, text: str) -> None:
    """Print the verdict summary and keep a copy next to the artifacts."""
    if not text.endswith("\n"):
        text += "\n"
    (art / "summary.txt").write_text(text, encoding="utf-8")
    print(text, end="")

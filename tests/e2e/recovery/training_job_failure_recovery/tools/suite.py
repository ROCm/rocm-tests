#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Training-job failure recovery suite.

Four scenarios. Each one breaks a training job or a GPU in a specific way,
checks that the failure is reported cleanly and that the GPU is freed, and
then starts a new job on the same GPUs that must match a checksum.

  vram_oom_then_next_job          allocation larger than free VRAM
  ddp_rank_stall_timeout          one DDP rank stops launching work
  reset_idle_gpu_then_next_job    amd-smi resets an idle GPU
  caching_allocator_fragmentation small blocks leave no hole big enough

This process never touches the GPU itself. All GPU work runs in worker.py
child processes so that their exit and memory release can be checked.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
WORKER = ROOT / "worker.py"
SAMPLES = ROOT / "dmesg_samples"
MIB = 2**20
GIB = 2**30
IDLE_VRAM_BYTES = 1 * GIB
VRAM_SLACK_BYTES = 256 * MIB
RELEASE_WAIT_SEC = 60
AMD_SMI_TIMEOUT_SEC = 30
RESET_TIMEOUT_SEC = 300
MIN_STARTUP_SEC = 60
KFD_RELEASE_WAIT_SEC = 15
WEIGHT_TOL = 1e-4
FRAG_MIN_CACHED_FREE = 0.25
FRAG_MAX_HOLE_SHARE = 0.01
NO_FRAG_ALLOC_CONF = "expandable_segments:False"
SCENARIOS = (
    "vram_oom_then_next_job",
    "ddp_rank_stall_timeout",
    "reset_idle_gpu_then_next_job",
    "caching_allocator_fragmentation",
)
DMESG_ERR = re.compile(
    r"gpu fault detected|protection_fault|page fault|io_page_fault|vm fault|job_timedout"
    r"|ring [a-z_0-9.]+ timeout|gpu reset|gpu recover|mode[12] reset|hw exception|\*error\*"
    r"|uncorrectable|poison|vram is lost|\bhang\b|\bhung\b|more_faults|overflow",
    re.IGNORECASE,
)
# GPU errors that the kernel logs without an amdgpu or kfd prefix.
DMESG_ERR_UNPREFIXED = re.compile(r"ih_fifo overflow|memory fault error|sdma_v[0-9_]+.*fault", re.IGNORECASE)
KFD_ROOT = Path("/sys/class/kfd/kfd")
REJECTED_ENV = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
JOB_TAG_VAR = "TJFR_JOB"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- system queries


def amd_smi() -> str | None:
    return shutil.which("amd-smi") or ("/opt/rocm/bin/amd-smi" if Path("/opt/rocm/bin/amd-smi").exists() else None)


def amd_smi_json(args: list[str], timeout: float = AMD_SMI_TIMEOUT_SEC) -> dict | list | None:
    exe = amd_smi()
    if not exe:
        return None
    try:
        proc = subprocess.run(
            [exe, *args, "--json"], capture_output=True, text=True, check=False, timeout=max(1.0, timeout)
        )
    except subprocess.TimeoutExpired:
        return None
    if proc.returncode != 0:
        return None
    # amd-smi can print "[WARN] ..." lines ahead of the JSON document.
    lines = proc.stdout.splitlines()
    for i, line in enumerate(lines):
        if line.strip() in ("[", "{") or line.lstrip().startswith(("[{", '{"')):
            try:
                return json.loads("\n".join(lines[i:]))
            except json.JSONDecodeError:
                return None
    return None


def smi_index_by_bdf(timeout: float = AMD_SMI_TIMEOUT_SEC) -> dict[str, int]:
    payload = amd_smi_json(["list"], timeout)
    if not isinstance(payload, list):
        return {}
    return {str(gpu["bdf"]).lower(): int(gpu["gpu"]) for gpu in payload if "bdf" in gpu and "gpu" in gpu}


def vram_used(bdfs: list[str], timeout: float = AMD_SMI_TIMEOUT_SEC) -> dict[str, int] | None:
    """Used VRAM per GPU from amd-smi. Works inside a container, unlike amd-smi process.

    None when amd-smi fails, times out, or does not report every GPU.
    """
    started = time.time()
    index = smi_index_by_bdf(timeout)
    payload = amd_smi_json(["metric", "-m"], timeout - (time.time() - started))
    gpus = payload.get("gpu_data") if isinstance(payload, dict) else payload
    if not index or not isinstance(gpus, list):
        return None
    by_index = {}
    for gpu in gpus:
        reading = (gpu.get("mem_usage") or {}).get("used_vram") or {}
        unit = {"B": 1, "KB": 1024, "MB": MIB, "GB": GIB}.get(str(reading.get("unit", "")).upper())
        try:
            by_index[int(gpu["gpu"])] = int(float(reading["value"]) * unit)
        except (KeyError, TypeError, ValueError):
            continue
    used = {}
    for bdf in bdfs:
        smi = index.get(bdf)
        if smi is None or smi not in by_index:
            return None
        used[bdf] = by_index[smi]
    return used


def dmesg_lines() -> list[str] | None:
    for cmd in (["dmesg"], ["sudo", "-n", "dmesg"]):
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=20)
            if proc.returncode == 0:
                return proc.stdout.splitlines()
        except (OSError, subprocess.SubprocessError):
            continue
    return None


def gpu_error_lines(lines: list[str]) -> list[str]:
    return [
        line
        for line in lines
        if (re.search(r"amdgpu|kfd", line, re.IGNORECASE) and DMESG_ERR.search(line))
        or DMESG_ERR_UNPREFIXED.search(line)
    ]


def new_gpu_errors(before: list[str] | None) -> list[str] | None:
    """GPU error lines logged since the snapshot. None means dmesg could not be read."""
    after = dmesg_lines()
    if before is None or after is None:
        return None
    seen = set(before)
    return gpu_error_lines([line for line in after if line not in seen])


def hive_peers(bdf: str) -> list[str]:
    """Other GPUs that share an XGMI hive with this one (empty when not XGMI-linked).

    A missing hive file means no XGMI link. Any other read error raises, because
    resetting a GPU whose hive is unknown can reset every GPU in that hive.
    """
    if not Path(f"/sys/bus/pci/devices/{bdf}").is_dir():
        raise RuntimeError(f"{bdf} is not in /sys/bus/pci/devices; cannot tell whether it is XGMI-linked")
    hive_file = Path(f"/sys/bus/pci/devices/{bdf}/xgmi_hive_info/xgmi_hive_id")
    try:
        hive = hive_file.read_text().strip()
    except FileNotFoundError:
        return []
    except OSError as exc:
        raise RuntimeError(f"cannot read {hive_file}: {exc}") from exc
    if hive in ("", "0"):
        return []
    peers = []
    for other in Path("/sys/bus/pci/devices").glob("*/xgmi_hive_info/xgmi_hive_id"):
        dev = other.parent.parent.name.lower()
        try:
            other_hive = other.read_text().strip()
        except OSError as exc:
            raise RuntimeError(f"cannot read {other}: {exc}") from exc
        if dev != bdf and other_hive == hive:
            peers.append(dev)
    return sorted(peers)


def kfd_gpu_ids(bdf: str) -> set[int]:
    """KFD gpu_id values of the topology nodes at this PCI address."""
    domain, bus, rest = bdf.split(":")
    dev, fn = rest.split(".")
    location = (int(bus, 16) << 8) | (int(dev, 16) << 3) | int(fn, 16)
    ids = set()
    for node in (KFD_ROOT / "topology" / "nodes").glob("*"):
        try:
            gpu_id = int((node / "gpu_id").read_text())
            props = dict(
                line.split() for line in (node / "properties").read_text().splitlines() if len(line.split()) == 2
            )
        except (OSError, ValueError):
            continue
        if gpu_id and int(props.get("domain", -1)) == int(domain, 16) and int(props.get("location_id", -1)) == location:
            ids.add(gpu_id)
    return ids


def kfd_clients(bdf: str) -> list[dict]:
    """Processes that hold VRAM or queues on this GPU, from /sys/class/kfd/kfd/proc.

    KFD lists every ROCm process on the host, including processes in other containers,
    so this shows users that a VRAM threshold misses. Raises when KFD cannot be read.
    """
    ids = kfd_gpu_ids(bdf)
    if not ids:
        raise RuntimeError(f"no KFD topology node has PCI address {bdf}")
    proc_root = KFD_ROOT / "proc"
    if not proc_root.is_dir():
        raise RuntimeError(f"{proc_root} is missing; cannot tell which processes use {bdf}")
    clients = []
    for pdir in proc_root.iterdir():
        holds = []
        try:
            for gpu_id in ids:
                vram_file = pdir / f"vram_{gpu_id}"
                if vram_file.exists() and int(vram_file.read_text()) > 0:
                    holds.append(f"{int(vram_file.read_text()) // MIB} MiB VRAM")
            queues = pdir / "queues"
            if queues.is_dir():
                count = sum(1 for q in queues.iterdir() if int((q / "gpuid").read_text()) in ids)
                if count:
                    holds.append(f"{count} queue(s)")
        except FileNotFoundError:
            continue  # the process exited during the scan
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"cannot read {pdir}: {exc}") from exc
        if holds:
            clients.append({"pid": int(pdir.name), "holds": ", ".join(holds)})
    return clients


def gpus_in_use(bdfs: list[str], wait_sec: float = KFD_RELEASE_WAIT_SEC) -> dict[str, list[dict]]:
    """KFD clients per GPU, waiting briefly because KFD drops an exited process asynchronously."""
    deadline = time.time() + wait_sec
    while True:
        users = {b: c for b in bdfs if (c := kfd_clients(b))}
        if not users or time.time() > deadline:
            return users
        time.sleep(0.5)


# ---------------------------------------------------------------- process helpers


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def worker_env(gpus: list[int], extra: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for a worker that may use only these GPUs.

    ROCR_VISIBLE_DEVICES limits the worker at the ROCr level, so it never opens the other
    GPUs and KFD shows no process from this suite on them (needed for the reset check).
    main() rejects these variables when the caller sets them, so the indexes here are the
    unfiltered ROCr order, and gpu_bdfs() maps them to PCI addresses with this same env.
    """
    env = os.environ.copy()
    for var in REJECTED_ENV:
        env.pop(var, None)
    env["ROCR_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
    env.update(extra or {})
    return env


_job_ids = itertools.count()


def launch(cmd: list[str], env: dict[str, str], log_path: Path) -> subprocess.Popen:
    """Start a worker. Every process it starts inherits a unique TJFR_JOB tag."""
    tag = f"{os.getpid()}-{next(_job_ids)}"
    with log_path.open("w") as handle:
        proc = subprocess.Popen(
            cmd, env={**env, JOB_TAG_VAR: tag}, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True
        )
    proc.tag = tag  # type: ignore[attr-defined]
    return proc


def tagged_pids(tag: str) -> set[int]:
    """Live processes whose environment carries this job tag.

    The tag is inherited, so this finds torchrun ranks that run in their own session and
    ranks whose launcher already exited, without trusting a PID that may have been reused.
    """
    needle = f"\0{JOB_TAG_VAR}={tag}\0".encode()
    found = set()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if needle in b"\0" + (entry / "environ").read_bytes() + b"\0" and alive(int(entry.name)):
                found.add(int(entry.name))
        except OSError:
            continue
    found.discard(os.getpid())
    return found


def alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[-1].split()[0]
    except OSError:
        return False
    return state != "Z"


def kill_tree(proc: subprocess.Popen, wait_sec: float = 30) -> bool:
    """SIGKILL the launcher and every process that carries its job tag; True once all are gone."""
    deadline = time.time() + wait_sec
    while True:
        pids = tagged_pids(proc.tag)
        if proc.poll() is None:
            pids.add(proc.pid)
        if not pids:
            return True
        if time.time() > deadline:
            return False
        for pid in pids:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=0.5)


def run(cmd: list[str], env: dict[str, str], log_path: Path, timeout: float) -> int:
    """Run a worker to completion. Fails when it overruns or leaves any process behind."""
    proc = launch(cmd, env, log_path)
    try:
        rc = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        gone = kill_tree(proc)
        raise RuntimeError(
            f"{log_path.name}: no exit after {timeout:.0f}s; killed it and its child processes"
            + ("" if gone else " (some were still running 30 s later)")
        ) from None
    finally:
        if proc.poll() is None:
            kill_tree(proc)
    leftovers = tagged_pids(proc.tag)
    if leftovers:
        gone = kill_tree(proc)
        raise RuntimeError(
            f"{log_path.name}: exited {rc} but left processes {sorted(leftovers)} running"
            + ("; killed them" if gone else "; some survived SIGKILL")
        )
    return rc


def tail(path: Path, n: int = 1500) -> str:
    return path.read_text(errors="replace")[-n:] if path.exists() else ""


def job_cmd(nproc: int, result: Path, args: argparse.Namespace, *extra: str, steps: int | None = None) -> list[str]:
    body = [
        str(WORKER),
        "job",
        "--result",
        str(result),
        "--seed",
        str(args.seed),
        "--steps",
        str(steps or args.steps),
        *extra,
    ]
    if nproc == 1:
        return [sys.executable, *body]
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--nnodes",
        "1",
        "--nproc_per_node",
        str(nproc),
        "--master_addr",
        "127.0.0.1",
        "--master_port",
        str(free_port()),
        *body,
    ]


def run_job(
    name: str, gpus: list[int], work: Path, args: argparse.Namespace, *extra: str, steps: int | None = None
) -> dict:
    result = work / f"{name}.json"
    result.unlink(missing_ok=True)
    rc = run(
        job_cmd(len(gpus), result, args, "--state", str(work / f"{name}.pt"), *extra, steps=steps),
        worker_env(gpus),
        work / f"{name}.log",
        args.timeout,
    )
    if rc != 0 or not result.exists():
        raise RuntimeError(f"{name} exited {rc}\n{tail(work / f'{name}.log')}")
    return json.loads(result.read_text())


def compare_jobs(reference: dict, got: dict, work: Path, ref_name: str, got_name: str) -> dict:
    import torch

    ref_state = torch.load(work / f"{ref_name}.pt", map_location="cpu")
    got_state = torch.load(work / f"{got_name}.pt", map_location="cpu")
    same_keys = ref_state.keys() == got_state.keys()
    # max() can skip a NaN that follows a finite value, so every difference is checked first.
    weight_diffs = [
        float((ref_state[k].float() - got_state[k].float()).abs().max()) for k in ref_state if k in got_state
    ]
    weights_finite = all(torch.isfinite(t.float()).all() for t in got_state.values()) and all(
        math.isfinite(d) for d in weight_diffs
    )
    loss_diffs = [abs(a - b) for a, b in zip(reference["losses"], got["losses"], strict=False)]
    losses_finite = all(math.isfinite(d) for d in loss_diffs)
    weight_diff = max(weight_diffs) if weights_finite and weight_diffs else math.inf
    loss_diff = max(loss_diffs) if losses_finite and loss_diffs else math.inf
    ok = (
        got["buffer"]["ok"]
        and got["allreduce_ok"]
        and same_keys
        and len(reference["losses"]) == len(got["losses"])
        and weight_diff <= WEIGHT_TOL
        and loss_diff <= WEIGHT_TOL
    )
    return {
        "ok": bool(ok),
        "buffer_checksum_ok": got["buffer"]["ok"],
        "buffer_gib": round(got["buffer"]["bytes"] / GIB, 1),
        "allreduce_ok": got["allreduce_ok"],
        "weights_sha256_match": reference["weights_sha256"] == got["weights_sha256"],
        "max_weight_diff": weight_diff if math.isfinite(weight_diff) else "not finite",
        "max_loss_diff": loss_diff if math.isfinite(loss_diff) else "not finite",
    }


def wait_vram_back(baseline: dict[str, int] | None, bdfs: list[str]) -> tuple[bool, dict | None]:
    """Wait until every GPU is back within VRAM_SLACK_BYTES of its baseline."""
    if baseline is None:
        return False, None
    deadline = time.time() + RELEASE_WAIT_SEC
    growth = None
    while time.time() < deadline:
        now = vram_used(bdfs, min(AMD_SMI_TIMEOUT_SEC, deadline - time.time()))
        if now is not None:
            growth = {b: now[b] - baseline[b] for b in bdfs}
            if all(g <= VRAM_SLACK_BYTES for g in growth.values()):
                return True, {b: round(g / MIB) for b, g in growth.items()}
        time.sleep(1)
    return False, {b: round(g / MIB) for b, g in growth.items()} if growth else None


# ---------------------------------------------------------------- scenarios


def scenario_oom(gpus: list[int], bdfs: list[str], work: Path, args: argparse.Namespace) -> dict:
    gpu, bdf = gpus[:1], bdfs[:1]
    reference = run_job("reference", gpu, work, args, "--alloc-frac", str(args.alloc_frac))
    baseline = vram_used(bdf)
    before = dmesg_lines()

    result = work / "oom.json"
    result.unlink(missing_ok=True)
    rc = run(
        [sys.executable, str(WORKER), "oom", "--result", str(result), "--seed", str(args.seed)],
        worker_env(gpu),
        work / "oom.log",
        args.timeout,
    )
    oom = json.loads(result.read_text()) if result.exists() else {}
    released, growth = wait_vram_back(baseline, bdf)

    after = run_job("next_job", gpu, work, args, "--alloc-frac", str(args.alloc_frac))
    compared = compare_jobs(reference, after, work, "reference", "next_job")
    # Read after the next job too: a fault it triggers must fail the scenario.
    errors = new_gpu_errors(before)
    checks = {
        "oom_raised": bool(oom.get("oom_raised")),
        "process_exited_with_error": rc != 0,
        "vram_released": released,
        "dmesg_readable": errors is not None,
        "no_gpu_reset_or_fault_in_dmesg": errors == [],
        "next_job_matches_checksum": compared["ok"],
    }
    return {
        "checks": checks,
        "oom_message": oom.get("message"),
        "requested_gib": round(oom.get("request_bytes", 0) / GIB, 1),
        "free_gib": round(oom.get("free_bytes", 0) / GIB, 1),
        "exit_code": rc,
        "vram_growth_mib": growth,
        "new_dmesg_errors": errors,
        "next_job": compared,
    }


def scenario_stall(gpus: list[int], bdfs: list[str], work: Path, args: argparse.Namespace) -> dict:
    if len(gpus) < 2:
        return {"status": "FAIL", "reason": "needs at least 2 GPUs in --gpus"}
    world = len(gpus)
    stall_rank = world - 1
    reference = run_job("reference", gpus, work, args)
    baseline = vram_used(bdfs)
    before = dmesg_lines()

    port = free_port()
    result = work / "stall.json"
    for old in work.glob("stall.json.rank*"):
        old.unlink()
    env = worker_env(
        gpus,
        {
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "WORLD_SIZE": str(world),
            "TORCH_NCCL_ASYNC_ERROR_HANDLING": "2",
            # Some PyTorch builds wait this long (60 s) after a timeout before they abort the
            # communicator, even with TORCH_NCCL_DUMP_ON_TIMEOUT=0. The limit measures the timeout.
            "TORCH_NCCL_WAIT_TIMEOUT_DUMP_MILSEC": "1000",
        },
    )
    procs = []
    launched = []
    hung = []
    stalled_alive = False
    try:
        for rank in range(world):
            rank_env = dict(env, RANK=str(rank), LOCAL_GPU=str(rank))
            cmd = [
                sys.executable,
                str(WORKER),
                "stall",
                "--result",
                str(result),
                "--seed",
                str(args.seed),
                "--pg-timeout",
                str(args.pg_timeout),
                "--stall-rank",
                str(stall_rank),
                "--stall-after",
                str(args.stall_after),
            ]
            procs.append(launch(cmd, rank_env, work / f"stall_rank{rank}.log"))
            launched.append(time.time())
        # Each rank gets --timeout from its own launch; main() checks that this covers
        # --pg-timeout + --stall-slack, so a rank that overruns it has hung.
        for rank, proc in enumerate(procs[:stall_rank]):
            try:
                proc.wait(timeout=max(0.1, launched[rank] + args.timeout - time.time()))
            except subprocess.TimeoutExpired:
                hung.append(rank)
        stalled_alive = procs[stall_rank].poll() is None
    finally:
        # Also runs on Ctrl-C: the stalled rank would otherwise sleep forever holding its GPU.
        all_gone = all([kill_tree(proc) for proc in procs])
    waiters = procs[:stall_rank]
    released, growth = wait_vram_back(baseline, bdfs)

    stall_info = {}
    stall_file = Path(f"{result}.rank{stall_rank}")
    if stall_file.exists():
        stall_info = json.loads(stall_file.read_text())
    ranks = []
    for rank, proc in enumerate(waiters):
        path = Path(f"{result}.rank{rank}")
        info = json.loads(path.read_text()) if path.exists() else {}
        waited = None
        if "failed_at" in info and "stalled_at" in stall_info:
            waited = round(info["failed_at"] - stall_info["stalled_at"], 1)
        # Some PyTorch builds raise "communicator was aborted" after the watchdog logs the timeout.
        watchdog_timeout = "collective operation timeout" in tail(work / f"stall_rank{rank}.log", 200_000)
        ranks.append(
            {
                "rank": rank,
                "exit_code": proc.returncode,
                "hung": rank in hung,
                "error": f"{info.get('error_type', '')}: {info.get('message', '')[:160]}" if info else None,
                "watchdog_logged_timeout": watchdog_timeout,
                "timeout_error": bool(info) and ("timed out" in info.get("message", "").lower() or watchdog_timeout),
                "seconds_after_stall": waited,
                "destroyed_process_group": info.get("destroyed_process_group"),
            }
        )

    after = run_job("next_job", gpus, work, args)
    compared = compare_jobs(reference, after, work, "reference", "next_job")
    errors = new_gpu_errors(before)
    limit = args.pg_timeout + args.stall_slack
    checks = {
        "stalled_rank_reached_stall_point": bool(stall_info),
        "stalled_rank_still_alive_when_others_left": stalled_alive,
        "no_rank_exceeded_timeout": not hung,
        "every_waiting_rank_left_with_timeout_error": all(r["timeout_error"] and not r["hung"] for r in ranks),
        "waiting_ranks_left_within_limit": all(
            r["seconds_after_stall"] is not None and r["seconds_after_stall"] <= limit for r in ranks
        ),
        "all_rank_processes_gone": all_gone,
        "vram_released": released,
        "dmesg_readable": errors is not None,
        "no_gpu_reset_or_fault_in_dmesg": errors == [],
        "next_job_matches_checksum": compared["ok"],
    }
    return {
        "checks": checks,
        "pg_timeout_sec": args.pg_timeout,
        "limit_sec": limit,
        "stalled_rank": stall_rank,
        "waiting_ranks": ranks,
        "vram_growth_mib": growth,
        "new_dmesg_errors": errors,
        "next_job": compared,
    }


def scenario_reset(gpus: list[int], bdfs: list[str], work: Path, args: argparse.Namespace) -> dict:
    if len(gpus) < 2:
        return {"status": "FAIL", "reason": "needs at least 2 GPUs in --gpus (the last is reset, the rest are not)"}
    reset_gpu, reset_bdf = gpus[-1], bdfs[-1]
    peers = hive_peers(reset_bdf)
    if peers:
        return {
            "status": "SKIP",
            "reason": (
                f"GPU {reset_bdf} is XGMI-linked with {len(peers)} other GPU(s). amd-smi reset on one GPU "
                "of an XGMI hive resets every GPU in the hive (MODE1), so no GPU is left that was not reset. "
                "This scenario runs only on GPUs without XGMI links."
            ),
            "hive_peers": peers,
        }
    exe = amd_smi()
    smi_index = smi_index_by_bdf().get(reset_bdf)
    can_sudo = os.geteuid() == 0 or subprocess.run(["sudo", "-n", "true"], check=False).returncode == 0
    if not can_sudo or exe is None or smi_index is None:
        return {
            "status": "FAIL",
            "reason": "amd-smi reset needs root or passwordless sudo and amd-smi must list the GPU to reset",
        }

    reference = run_job("reference", gpus, work, args)
    reset_reference = run_job("reset_gpu_reference", [reset_gpu], work, args, "--alloc-frac", str(args.alloc_frac))
    baseline = vram_used(bdfs)
    before = dmesg_lines()
    # A reset of one GPU suspends and signals every ROCm process on the host, so a job on any
    # other GPU can abort or stop making progress. No process may run during the reset.
    users = gpus_in_use(bdfs)
    if users:
        return {"status": "FAIL", "reason": "GPUs are in use; not resetting", "kfd_clients": users}
    reset_cmd = [exe, "reset", "-G", "-g", str(smi_index)]
    if os.geteuid() != 0:
        reset_cmd = ["sudo", "-n", *reset_cmd]
    try:
        reset = subprocess.run(
            reset_cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=RESET_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        return {"status": "FAIL", "reason": f"amd-smi reset did not return within {RESET_TIMEOUT_SEC}s"}
    reset_output = (reset.stdout + reset.stderr).strip()[-400:]
    middle = dmesg_lines()
    errors = new_gpu_errors(before)
    lines_reset = [line for line in errors or [] if reset_bdf in line.lower()]
    lines_other = [line for line in errors or [] if reset_bdf not in line.lower()]

    next_job = run_job("next_job", gpus, work, args)
    compared = compare_jobs(reference, next_job, work, "reference", "next_job")
    reset_after = run_job("reset_gpu_after_reset", [reset_gpu], work, args, "--alloc-frac", str(args.alloc_frac))
    reset_compared = compare_jobs(reset_reference, reset_after, work, "reset_gpu_reference", "reset_gpu_after_reset")
    released, growth = wait_vram_back(baseline, bdfs)
    # Second window: the reset lines are expected before it, the jobs after it must log nothing.
    errors_after = new_gpu_errors(middle)
    checks = {
        "reset_command_succeeded": reset.returncode == 0,
        "dmesg_readable": errors is not None,
        "dmesg_shows_reset_on_reset_gpu": bool(lines_reset),
        "dmesg_shows_nothing_on_other_gpus": errors is not None and not lines_other,
        "next_job_on_every_gpu_matches_checksum": compared["ok"],
        "reset_gpu_job_matches_checksum": reset_compared["ok"],
        # The job sizes its buffer from free VRAM, so a GPU that lost memory would still pass
        # the checksum; compare free VRAM with the run before the reset.
        "reset_gpu_free_vram_same_as_before_reset": (
            reset_after["free_bytes_at_start"] >= reset_reference["free_bytes_at_start"] - VRAM_SLACK_BYTES
        ),
        "vram_released_on_every_gpu": released,
        "no_gpu_error_after_reset": errors_after == [],
    }
    return {
        "checks": checks,
        "reset_gpu": reset_bdf,
        "amd_smi_index": smi_index,
        "reset_output": reset_output,
        "dmesg_lines_reset_gpu": len(lines_reset),
        "dmesg_lines_other": lines_other[:20],
        "dmesg_errors_after_reset": (errors_after or [])[:20],
        "vram_growth_mib": growth,
        "reset_gpu_free_gib_before_after": [
            round(reset_reference["free_bytes_at_start"] / GIB, 2),
            round(reset_after["free_bytes_at_start"] / GIB, 2),
        ],
        "next_job": compared,
        "reset_gpu_job": reset_compared,
    }


def fragment_checks(frag: dict) -> dict:
    # worker.py asks for device-free + half of cached-free, so total free memory is enough
    # and only the missing hole can cause the OOM.
    total = frag.get("total_bytes", 0) or 1
    request = frag.get("request_bytes", 0)
    cached_free = frag.get("cached_free_bytes", 0)
    hole = frag.get("largest_hole_bytes", 0)
    return {
        # Measured, not a fixed segment count, so the check holds on any VRAM size.
        "allocator_fragmented": cached_free >= FRAG_MIN_CACHED_FREE * total
        and 0 < hole <= FRAG_MAX_HOLE_SHARE * cached_free,
        "request_larger_than_any_hole": request > hole,
        "oom_raised": bool(frag.get("oom_raised")),
        "empty_cache_keeps_memory_while_blocks_held": frag.get("reserved_after_empty_cache_with_blocks_held_bytes", 0)
        >= frag.get("reserved_bytes", 0) - VRAM_SLACK_BYTES,
    }


def frag_summary(frag: dict) -> dict:
    return {
        "blocks": frag.get("blocks"),
        "segments": frag.get("segments"),
        "cached_free_gib": round(frag.get("cached_free_bytes", 0) / GIB, 1),
        "device_free_gib": round(frag.get("device_free_bytes", 0) / GIB, 1),
        "largest_hole_mib": round(frag.get("largest_hole_bytes", 0) / MIB, 1),
        "request_gib": round(frag.get("request_bytes", 0) / GIB, 1),
        "oom_message": frag.get("message"),
    }


def scenario_fragmentation(gpus: list[int], bdfs: list[str], work: Path, args: argparse.Namespace) -> dict:
    gpu, bdf = gpus[:1], bdfs[:1]
    env = worker_env(gpu, {"PYTORCH_HIP_ALLOC_CONF": NO_FRAG_ALLOC_CONF, "PYTORCH_CUDA_ALLOC_CONF": NO_FRAG_ALLOC_CONF})
    baseline = vram_used(bdf)
    before = dmesg_lines()
    phases = {}
    checks = {}
    for release in ("empty_cache", "exit"):
        result = work / f"fragment_{release}.json"
        result.unlink(missing_ok=True)
        rc = run(
            [
                sys.executable,
                str(WORKER),
                "fragment",
                "--result",
                str(result),
                "--release",
                release,
                "--fill",
                str(args.fill),
                "--block-kib",
                str(args.block_kib),
            ],
            env,
            work / f"fragment_{release}.log",
            args.timeout,
        )
        frag = json.loads(result.read_text()) if result.exists() else {}
        released, growth = wait_vram_back(baseline, bdf)
        for key, value in fragment_checks(frag).items():
            checks[f"{release}: {key}"] = value
        checks[f"{release}: process_exited_cleanly"] = rc == 0
        if release == "empty_cache":
            checks["empty_cache: reserved_memory_released_after_free"] = (
                frag.get("reserved_after_release_bytes", -1) == 0
            )
        checks[f"{release}: vram_back_after_exit"] = released
        phases[release] = {**frag_summary(frag), "exit_code": rc, "vram_growth_mib": growth}

    request = (
        int(json.loads((work / "fragment_empty_cache.json").read_text()).get("request_bytes", 0))
        if (work / "fragment_empty_cache.json").exists()
        else 0
    )
    next_job = run_job("next_job", gpu, work, args, "--alloc-bytes", str(request))
    errors = new_gpu_errors(before)
    checks["dmesg_readable"] = errors is not None
    checks["no_gpu_reset_or_fault_in_dmesg"] = errors == []
    checks["next_process_same_allocation_matches_checksum"] = (
        request > 0 and next_job["buffer"]["ok"] and next_job["buffer"]["bytes"] >= request - 4
    )
    return {
        "checks": checks,
        "alloc_conf": NO_FRAG_ALLOC_CONF,
        "phases": phases,
        "new_dmesg_errors": errors,
        "next_job_buffer_gib": round(next_job["buffer"]["bytes"] / GIB, 1),
    }


# ---------------------------------------------------------------- main


def dmesg_self_test() -> str | None:
    """The error pattern must catch every sample GPU error and none of the benign lines."""
    errors = (SAMPLES / "gpu_errors.txt").read_text().splitlines()
    benign = (SAMPLES / "benign.txt").read_text().splitlines()
    missed = [line for line in errors if line.strip() and not gpu_error_lines([line])]
    flagged = gpu_error_lines(benign)
    if missed or flagged:
        return f"dmesg pattern self-test failed: missed={missed[:3]} flagged={flagged[:3]}"
    return None


def gpu_bdfs(gpus: list[int]) -> list[str]:
    proc = subprocess.run(
        [sys.executable, str(WORKER), "info"],
        env=worker_env(gpus),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"could not query GPUs: {proc.stdout[-800:]}{proc.stderr[-800:]}")
    devices = json.loads(proc.stdout.strip().splitlines()[-1])["devices"]
    if len(devices) != len(gpus):
        raise RuntimeError(f"asked for GPUs {gpus} but PyTorch sees {len(devices)}")
    bdfs = [d["bdf"].lower() for d in devices]
    if len(set(bdfs)) != len(bdfs):
        raise RuntimeError(
            f"GPUs {gpus} report PCI addresses {bdfs}; PyTorch gives the same address to more than "
            "one device, so VRAM and XGMI checks cannot tell them apart. This happens when a GPU is "
            "split into compute partitions (for example CPX); run on GPUs in SPX mode"
        )
    return bdfs


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--gpus",
        default="0,1,2,3",
        help="GPU indexes in ROCr order, the order rocminfo lists GPU agents (default 0,1,2,3). "
        "Scenarios 2 and 3 use all of them; scenario 3 resets the last",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        choices=(*SCENARIOS, "all"),
        help="scenario to run; repeat for more than one (default: all)",
    )
    parser.add_argument("--workdir", type=Path, default=Path(os.environ.get("TJFR_WORKDIR", "/tmp/tjfr-results")))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--steps", type=int, default=20, help="training steps in each checksum job")
    parser.add_argument(
        "--alloc-frac",
        type=float,
        default=0.90,
        help="share of free VRAM the OOM and reset scenarios' full-VRAM jobs allocate",
    )
    parser.add_argument("--pg-timeout", type=float, default=30.0, help="process-group timeout for the stall (s)")
    parser.add_argument("--stall-after", type=int, default=10, help="steps before the last rank stalls")
    parser.add_argument(
        "--stall-slack",
        type=float,
        default=30.0,
        help="seconds allowed past --pg-timeout for waiting ranks to report the error",
    )
    parser.add_argument("--fill", type=float, default=0.90, help="share of free VRAM to fill with small blocks")
    parser.add_argument("--block-kib", type=int, default=4096, help="block size for the fragmentation fill")
    parser.add_argument("--timeout", type=float, default=600.0, help="limit for any one child process (s)")
    return parser.parse_args()


def _preflight(args: argparse.Namespace) -> tuple[list[int], list[str]] | None:
    """Validate CLI args, environment, dmesg access, and GPU idle state."""
    for var in REJECTED_ENV:
        if var in os.environ:
            print(
                f"FAIL {var} is set; it can reorder GPUs so --gpus would pick other devices. "
                "Unset it and choose GPUs with --gpus"
            )
            return None
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    if not gpus or len(set(gpus)) != len(gpus):
        print(f"FAIL --gpus must list one or more different GPU indexes, got {args.gpus!r}")
        return None
    if args.timeout < args.pg_timeout + args.stall_slack + MIN_STARTUP_SEC:
        print(
            f"FAIL --timeout {args.timeout:.0f}s must be at least --pg-timeout + --stall-slack + "
            f"{MIN_STARTUP_SEC}s (startup) = {args.pg_timeout + args.stall_slack + MIN_STARTUP_SEC:.0f}s"
        )
        return None
    args.workdir.mkdir(parents=True, exist_ok=True)
    problem = dmesg_self_test()
    if problem:
        print(f"FAIL {problem}")
        return None
    if dmesg_lines() is None:
        print("FAIL dmesg is not readable; run as root, grant CAP_SYSLOG, or allow passwordless sudo")
        return None
    return _check_gpus_idle(gpus)


def _check_gpus_idle(gpus: list[int]) -> tuple[list[int], list[str]] | None:
    try:
        bdfs = gpu_bdfs(gpus)
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"FAIL {exc}")
        return None
    used = vram_used(bdfs)
    if used is None:
        print("FAIL amd-smi metric -m did not report VRAM for the selected GPUs")
        return None
    busy = {b: round(u / MIB) for b, u in used.items() if u > IDLE_VRAM_BYTES}
    if busy:
        print(f"FAIL GPUs already in use (used VRAM MiB): {busy}")
        return None
    try:
        clients = gpus_in_use(bdfs)
    except RuntimeError as exc:
        print(f"FAIL {exc}")
        return None
    if clients:
        print(f"FAIL GPUs already in use (ROCm processes from /sys/class/kfd/kfd/proc): {clients}")
        return None
    log(f"GPUs {gpus} -> {bdfs}; used VRAM MiB {[round(u / MIB) for u in used.values()]}")
    return gpus, bdfs


def main() -> int:
    args = _parse_args()
    requested = args.scenario or ["all"]
    if "all" in requested:
        requested = list(SCENARIOS)
    ready = _preflight(args)
    if ready is None:
        return 1
    gpus, bdfs = ready

    handlers = {
        "vram_oom_then_next_job": scenario_oom,
        "ddp_rank_stall_timeout": scenario_stall,
        "reset_idle_gpu_then_next_job": scenario_reset,
        "caching_allocator_fragmentation": scenario_fragmentation,
    }
    reports = []
    for name in requested:
        work = args.workdir / name
        work.mkdir(parents=True, exist_ok=True)
        log(f"START {name}")
        started = time.time()
        try:
            report = handlers[name](gpus, bdfs, work, args)
        except Exception as exc:
            report = {"status": "FAIL", "reason": str(exc)[-1500:]}
        if "status" not in report:
            failed = [k for k, ok in report["checks"].items() if not ok]
            report["status"] = "FAIL" if failed else "PASS"
            if failed:
                report["reason"] = "failed checks: " + ", ".join(failed)
        report = {"scenario": name, "seconds": round(time.time() - started, 1), **report}
        reports.append(report)
        log(f"{report['status']} {name}" + (f" - {report['reason']}" if report.get("reason") else ""))
        for key, ok in report.get("checks", {}).items():
            print(f"    {'ok  ' if ok else 'FAIL'} {key}")

    summary = {"gpus": gpus, "bdfs": bdfs, "reports": reports}
    try:
        import torch

        summary.update(torch=torch.__version__, hip=torch.version.hip)
    except ImportError:
        pass
    (args.workdir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    statuses = [r["status"] for r in reports]
    log("RESULT " + " ".join(f"{r['scenario']}={r['status']}" for r in reports))
    return 0 if all(s in ("PASS", "SKIP") for s in statuses) else 1


if __name__ == "__main__":
    sys.exit(main())

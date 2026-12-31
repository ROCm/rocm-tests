#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Self-contained runner for Omnistat 1.16 extras system tests on a GPU node."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
import urllib.request

RESULT_PREFIX = "OMNISTAT_RESULT "
SUPPORTED_ARCHS = frozenset({"gfx942", "gfx950"})

OMNISTAT_WHEEL_URL = (
    "https://stable.repo.amd.com/rocm/extras/omnistat/whl-next/omnistat/omnistat-1.16.0-py3-none-any.whl"
)
OMNISTAT_WHEEL_SHA256 = "58a6db1d790a9e19807dd61a89a181fb49d82d7c6875c0c7b3a51db5506af4e1"
VM_TGZ_URL = (
    "https://github.com/VictoriaMetrics/VictoriaMetrics/releases/download/"
    "v1.110.0/victoria-metrics-linux-amd64-v1.110.0.tar.gz"
)
VM_TGZ_SHA256 = "66c4df1b997097af951404cfcb0157fb0607c3c5223629bc690dec09e866dfda"

ST05_NETNS = "omnistatst05"
ST05_VETH_HOST = "vethst05h"
ST05_VETH_NS = "vethst05n"
ST05_HOST_IP = "10.9.9.1"
ST05_NS_IP = "10.9.9.2"
ST05_IPS = {"allow": "10.77.5.1", "neigh": "10.77.5.10", "prefix": "10.88.5.1"}


class SkipTestError(Exception):
    """Raised when a platform prerequisite is absent."""


class FailTestError(Exception):
    """Raised when a product or setup check fails."""


def _run(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    check = kwargs.pop("check", False)
    return subprocess.run(args, check=check, **kwargs)


def _urlopen_noproxy(url: str, timeout: float = 30.0):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(urllib.request.Request(url), timeout=timeout)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_verified(url: str, expected_sha256: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and _sha256(dest) == expected_sha256:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=180) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise FailTestError(f"failed to download {url}: {exc}") from exc
    actual = _sha256(tmp)
    if actual != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise FailTestError(f"SHA256 mismatch for {dest.name}: got {actual}, expected {expected_sha256}")
    tmp.replace(dest)
    return dest


def _kfd_gpu_archs() -> set[str]:
    nodes = Path("/sys/class/kfd/kfd/topology/nodes")
    found: set[str] = set()
    if not nodes.is_dir():
        return found
    for properties in nodes.glob("*/properties"):
        try:
            props = dict(line.split(None, 1) for line in properties.read_text().splitlines() if " " in line.strip())
            gpu_id = (properties.parent / "gpu_id").read_text().strip()
        except OSError:
            continue
        if gpu_id in ("", "0"):
            continue
        try:
            number = int(props.get("gfx_target_version", "").strip())
        except ValueError:
            continue
        if number:
            found.add(f"gfx{number // 10000}{number // 100 % 100:x}{number % 100:x}")
    return found


def _require_platform() -> None:
    archs = _kfd_gpu_archs()
    if not archs:
        raise SkipTestError("no KFD GPU arch (platform)")
    if not archs & SUPPORTED_ARCHS:
        raise SkipTestError(f"Omnistat extras suite supports gfx942/gfx950 only (host={sorted(archs)})")


def _discover_rocm(explicit: str) -> Path:
    path = Path(explicit)
    if (path / "bin").is_dir() and ((path / ".info" / "version").is_file() or (path / "bin" / "rocminfo").is_file()):
        return path.resolve()
    raise FailTestError(f"ROCm not found at {path}")


def _cache_dir() -> Path:
    return Path(os.environ.get("ROCM_TEST_OMNISTAT_CACHE", "/tmp/omnistat_extras_1_16_0"))


def _prepare(rocm: Path) -> dict[str, Path]:
    _require_platform()
    root = _cache_dir()
    wheel = _download_verified(OMNISTAT_WHEEL_URL, OMNISTAT_WHEEL_SHA256, root / "omnistat-1.16.0-py3-none-any.whl")
    tgz = _download_verified(VM_TGZ_URL, VM_TGZ_SHA256, root / "vm.tgz")

    venv = root / ".venv"
    python = venv / "bin" / "python"
    if not python.is_file():
        venv.parent.mkdir(parents=True, exist_ok=True)
        res = _run([sys.executable, "-m", "venv", str(venv)], capture_output=True, text=True)
        if res.returncode != 0 or not python.is_file():
            raise FailTestError(f"failed to create venv: {res.stderr[-400:]}")
        pip = venv / "bin" / "pip"
        _run([str(pip), "install", "-q", "-U", "pip"], check=True, capture_output=True, text=True)
        inst = _run([str(pip), "install", "-q", str(wheel), "requests"], capture_output=True, text=True)
        if inst.returncode != 0:
            raise FailTestError(f"failed to install omnistat wheel: {inst.stderr[-400:]}")

    trace_lib = _ensure_trace_lib(venv, rocm)
    vm_bin = _extract_vm(root, tgz)
    return {"venv": venv, "trace_lib": trace_lib, "vm_binary": vm_bin}


def _ensure_trace_lib(venv: Path, rocm: Path) -> Path:
    builder = venv / "bin" / "omnistat-build-extras"
    if not builder.is_file():
        raise FailTestError("omnistat-build-extras missing from pinned 1.16.0 wheel")
    env = os.environ.copy()
    env["ROCM_PATH"] = str(rocm)
    env["PATH"] = f"{rocm / 'bin'}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{rocm / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    for attempt in range(2):
        printed = _run([str(builder), "--print-trace-lib"], env=env, capture_output=True, text=True).stdout
        for line in reversed((printed or "").splitlines()):
            candidate = Path(line.strip())
            if candidate.is_file():
                return candidate
        if attempt == 0:
            built = _run([str(builder), "--tracing"], env=env, capture_output=True, text=True)
            if built.returncode != 0:
                raise FailTestError(f"omnistat-build-extras --tracing failed: {built.stderr[-400:]}")
    raise FailTestError("libomnistat_trace.so not built by omnistat-build-extras --tracing")


def _extract_vm(root: Path, tgz: Path) -> Path:
    dest = root / "victoria-metrics-prod"
    if dest.is_file() and dest.stat().st_size > 1000:
        return dest
    with tarfile.open(tgz) as archive:
        member = next((m for m in archive.getmembers() if m.isfile() and Path(m.name).name == dest.name), None)
        if member is None:
            raise FailTestError(f"{tgz} missing {dest.name}")
        extracted = archive.extractfile(member)
        if extracted is None:
            raise FailTestError(f"could not read {dest.name} from {tgz}")
        with extracted, dest.open("wb") as out:
            shutil.copyfileobj(extracted, out)
    dest.chmod(0o755)
    return dest


def _base_env(venv: Path, rocm: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["ROCM_PATH"] = str(rocm)
    env["PATH"] = f"{venv / 'bin'}:{rocm / 'bin'}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{rocm / 'lib'}:{env.get('LD_LIBRARY_PATH', '')}"
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
        env.pop(key, None)
    env["NO_PROXY"] = "*"
    env["no_proxy"] = "*"
    return env


def _detect_features(venv: Path) -> dict[str, bool]:
    matches = list((venv / "lib").glob("python*/site-packages/omnistat")) + list(
        (venv / "lib64").glob("python*/site-packages/omnistat")
    )
    if not matches:
        raise FailTestError("prepared omnistat venv has no omnistat package")
    pkg = matches[0]
    return {
        "rccl": (pkg / "collector_trace_rccl.py").is_file() or (pkg / "collector_rccl_trace.py").is_file(),
        "kernel": (pkg / "collector_trace_kernel.py").is_file() or (pkg / "collector_kernel_trace.py").is_file(),
    }


def _visible_gpu_ids(rocm: Path, env: dict[str, str]) -> list[str]:
    for key in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        vis = env.get(key)
        if vis is not None and vis.strip():
            return [part.strip() for part in vis.split(",") if part.strip()]
    lib = rocm / "lib" / "libamdhip64.so"
    if not lib.is_file():
        return []
    script = (
        f"import ctypes; lib = ctypes.CDLL({str(lib)!r}); "
        "n = ctypes.c_int(-1); rc = lib.hipGetDeviceCount(ctypes.byref(n)); print(n.value if rc == 0 else 0)"
    )
    proc = _run([sys.executable, "-c", script], capture_output=True, text=True, env=env)
    try:
        count = max(0, int((proc.stdout or "0").strip().splitlines()[-1]))
    except ValueError:
        count = 0
    return [str(i) for i in range(count)]


def _require_gpu_rccl(rocm: Path, env: dict[str, str]) -> Path:
    if not Path("/dev/kfd").exists():
        raise SkipTestError("no /dev/kfd (platform)")
    if not ((rocm / "lib" / "librccl.so").is_file() or (rocm / "lib" / "librccl.so.1").is_file()):
        raise FailTestError(f"librccl missing under {rocm}")
    binary = rocm / "bin" / "all_reduce_perf"
    if not binary.is_file():
        raise FailTestError(f"all_reduce_perf missing under {rocm}/bin")
    if not _visible_gpu_ids(rocm, env):
        raise FailTestError(f"no visible GPUs under {rocm}")
    return binary


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_http(url: str, timeout: float = 30.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if _urlopen_noproxy(url, timeout=2.0).status == 200:
                return True
        except OSError:
            pass
        time.sleep(0.4)
    return False


@contextmanager
def _ephemeral_vm(workdir: Path, name: str, binary: Path):
    port = _free_port()
    datadir = workdir / f"{name}-vmdata"
    log_path = workdir / f"{name}-vm.log"
    datadir.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log_file:
        proc = subprocess.Popen(
            [
                str(binary),
                f"--storageDataPath={datadir}",
                "-memory.allowedPercent=10",
                "-retentionPeriod=1d",
                "-search.disableCache",
                "-search.latencyOffset=0",
                f"-httpListenAddr=:{port}",
            ],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        if not _wait_http(f"http://127.0.0.1:{port}/ready", timeout=15.0):
            raise FailTestError(f"VictoriaMetrics did not become ready; see {log_path}")
        yield {"port": port, "url": f"http://127.0.0.1:{port}", "host": "127.0.0.1"}
    finally:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()


def _query_vm(base: str, expr: str) -> list[dict[str, Any]]:
    url = f"{base}/api/v1/query?" + urlencode({"query": expr})
    try:
        with _urlopen_noproxy(url, timeout=30.0) as response:
            body = json.loads(response.read().decode())
    except HTTPError as exc:
        detail = exc.read().decode(errors="replace")[:400]
        raise FailTestError(f"PromQL HTTP {exc.code}: {detail}; expr={expr}") from exc
    if body.get("status") != "success":
        return []
    return body.get("data", {}).get("result", [])


def _wait_query(base: str, expr: str, timeout: float = 75.0) -> list[dict[str, Any]]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        rows = _query_vm(base, expr)
        if rows:
            return rows
        time.sleep(1.0)
    return []


def _write_config(
    path: Path,
    *,
    rocm: Path,
    collector_port: int,
    vm_host: str,
    vm_port: int,
    enable_rccl: bool = True,
    enable_kernel: bool = False,
    enable_amd_smi: bool = True,
    enable_network: bool = True,
    allowed_ips: str = "127.0.0.1, 0.0.0.0",
    job_detection_file: str = "/tmp/omni_rmsjobinfo",
) -> Path:
    path.write_text(f"""[omnistat.collectors]
port = {collector_port}
enable_rocm_smi = False
enable_amd_smi = {enable_amd_smi!s}
enable_ras_ecc = False
enable_rms = True
enable_rocprofiler = False
enable_network = {enable_network!s}
enable_vendor_counters = False
enable_host_metrics = True
enable_kernel_trace = {enable_kernel!s}
enable_rccl_trace = {enable_rccl!s}
enable_external = False
rocm_path = {rocm}
allowed_ips = {allowed_ips}

[omnistat.collectors.rms]
host_skip = "login.*"
enable_annotations = True
job_detection_mode = file-based
job_detection_file = {job_detection_file}

[omnistat.query]
prometheus_url = http://{vm_host}:{vm_port}

[omnistat.usermode]
external_victoria = True
external_victoria_endpoint = {vm_host}
external_victoria_port = {vm_port}
""")
    return path


def _stop_exporters(venv: Path, config: Path, jobid: str, work: Path, env: dict[str, str], log: Path) -> None:
    proc = _run(
        [str(venv / "bin" / "omnistat-usermode"), "--configfile", str(config), "--stopexporters", "--localjob", jobid],
        cwd=str(work),
        capture_output=True,
        text=True,
        env=env,
    )
    log.write_text(proc.stdout + "\n" + proc.stderr)
    time.sleep(2.0)


@contextmanager
def _localjob(
    venv: Path, config: Path, jobid: str, work: Path, cport: int, env: dict[str, str], start_log: Path, stop_log: Path
):
    work.mkdir(parents=True, exist_ok=True)
    run_env = dict(env)
    run_env.setdefault("HOSTNAME", f"omnistat-{jobid}")
    proc = _run(
        [
            str(venv / "bin" / "omnistat-usermode"),
            "--configfile",
            str(config),
            "--start",
            "--localjob",
            jobid,
            "--interval",
            "0.5",
            "--pushinterval",
            "1",
        ],
        cwd=str(work),
        capture_output=True,
        text=True,
        env=run_env,
    )
    start_log.write_text(proc.stdout + "\n" + proc.stderr)
    try:
        if proc.returncode != 0:
            raise FailTestError(f"omnistat-usermode --start failed: {proc.stderr[-400:]}")
        if "Missing exporter" in proc.stdout or "0 of 1 exporters" in proc.stdout:
            raise FailTestError("user-mode exporter did not bind")
        if not _wait_http(f"http://127.0.0.1:{cport}/metrics", timeout=40.0):
            raise FailTestError(f"collector http://127.0.0.1:{cport}/metrics not ready")
        yield
    finally:
        _stop_exporters(venv, config, jobid, work, run_env, stop_log)


def _run_rccl(binary: Path, env: dict[str, str], work: Path, log: Path, gpus: int) -> subprocess.CompletedProcess[str]:
    proc = _run(
        [str(binary), "-b", "8", "-e", "4M", "-f", "2", "-g", str(max(1, gpus))],
        cwd=str(work),
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    log.write_text(proc.stdout + "\n" + proc.stderr)
    return proc


def _rate_or_last(vm_url: str, jobid: str, by_clause: str, metric: str) -> dict[str, str]:
    rate_expr = (
        f'sum by ({by_clause}) (rate({metric}[5m]) * on (instance) group_left() (rmsjob_info{{jobid="{jobid}"}}))'
    )
    if _query_vm(vm_url, rate_expr):
        return {"status": "PASS"}
    last_expr = (
        f"sum by ({by_clause}) (last_over_time({metric}[5m]) "
        f'* on (instance) group_left() (rmsjob_info{{jobid="{jobid}"}}))'
    )
    if _query_vm(vm_url, last_expr):
        return {"status": "PASS"}
    return {"status": "FAIL", "reason": f"empty PromQL rate and last_over_time: {rate_expr}"}


def _action_st01_st04(rocm: Path, prep: dict[str, Path], workdir: Path) -> dict[str, Any]:
    venv, trace_lib, vm_bin = prep["venv"], prep["trace_lib"], prep["vm_binary"]
    if not _detect_features(venv)["rccl"]:
        raise FailTestError("pinned Omnistat 1.16 wheel has no RCCL trace collector")
    env = _base_env(venv, rocm)
    allreduce = _require_gpu_rccl(rocm, env)
    use_ids = _visible_gpu_ids(rocm, env)[:2]
    cport = _free_port()
    jobid = "st01"
    with _ephemeral_vm(workdir, "st01", vm_bin) as tsdb:
        cfg = _write_config(
            workdir / "st01.ini",
            rocm=rocm,
            collector_port=cport,
            vm_host=tsdb["host"],
            vm_port=tsdb["port"],
            enable_rccl=True,
            enable_kernel=False,
            job_detection_file=str(workdir / "st01_rmsjobinfo"),
        )
        run_env = dict(env, OMNISTAT_CONFIG=str(cfg), HIP_VISIBLE_DEVICES=",".join(use_ids))
        work = workdir / jobid
        gather = rocm / "bin" / "all_gather_perf"
        gather_rc: int | None = None
        with _localjob(venv, cfg, jobid, work, cport, run_env, workdir / "st01-start.log", workdir / "st01-stop.log"):
            wl = dict(
                run_env,
                ROCP_TOOL_LIBRARIES=str(trace_lib),
                OMNISTAT_TRACE_LOG_LEVEL="info",
                OMNISTAT_TRACE_ENDPOINT_PORT=str(cport),
                OMNISTAT_TRACE_MAX_INTERVAL="2",
                OMNISTAT_TRACE_DISABLE_KERNEL="1",
            )
            proc = _run_rccl(allreduce, wl, work, workdir / "st01-allreduce.log", gpus=len(use_ids))
            if proc.returncode != 0:
                raise FailTestError(f"all_reduce_perf failed rc={proc.returncode}: {(proc.stderr or '')[-400:]}")
            if gather.is_file():
                gproc = _run_rccl(gather, wl, work, workdir / "st01-allgather.log", gpus=len(use_ids))
                gather_rc = gproc.returncode
                if gather_rc != 0:
                    raise FailTestError(f"all_gather_perf failed rc={gather_rc}")

        log_text = proc.stdout + proc.stderr
        subtests: dict[str, dict[str, str]] = {}
        ok_log = "rccl trace summary" in log_text or "Collective test concluded" in log_text
        subtests["test_st01_allreduce_ran"] = (
            {"status": "PASS"} if ok_log else {"status": "FAIL", "reason": "expected AllReduce completion line missing"}
        )
        rows_rms = _query_vm(tsdb["url"], f'rmsjob_info{{jobid="{jobid}"}}')
        subtests["test_st01_rmsjob_info"] = (
            {"status": "PASS"} if rows_rms else {"status": "FAIL", "reason": f'rmsjob_info{{jobid="{jobid}"}} missing'}
        )
        rccl_expr = (
            f"sum(last_over_time(omnistat_rccl_collective_count[5m]) "
            f'* on (instance) group_left() (rmsjob_info{{jobid="{jobid}"}}))'
        )
        subtests["test_st01_rccl_collectives"] = (
            {"status": "PASS"}
            if _query_vm(tsdb["url"], rccl_expr)
            else {"status": "FAIL", "reason": f"no omnistat_rccl_collective_count for job {jobid}"}
        )
        subtests["test_st04_collective_rate"] = _rate_or_last(
            tsdb["url"], jobid, "collective", "omnistat_rccl_collective_count"
        )
        subtests["test_st04_size_bucket_bytes"] = _rate_or_last(
            tsdb["url"], jobid, "size_bucket", "omnistat_rccl_collective_total_bytes"
        )
        late_expr = (
            f"sum(increase(omnistat_rccl_late_records[5m]) "
            f'* on (instance) group_left() (rmsjob_info{{jobid="{jobid}"}}))'
        )
        subtests["test_st04_late_records"] = (
            {"status": "PASS"}
            if _query_vm(tsdb["url"], late_expr)
            else {"status": "FAIL", "reason": f"late-records query empty: {late_expr}"}
        )
        card_expr = (
            f"sum by (instance, card) (last_over_time(omnistat_rccl_collective_count[5m]) "
            f'* on (instance) group_left() (rmsjob_info{{jobid="{jobid}"}}))'
        )
        subtests["test_st04_per_card_counts"] = (
            {"status": "PASS"}
            if _query_vm(tsdb["url"], card_expr)
            else {"status": "FAIL", "reason": f"empty PromQL: {card_expr}"}
        )
        ar_expr = (
            f"sum by (datatype, size_bucket, comm_size) ("
            f'last_over_time(omnistat_rccl_collective_count{{collective="AllReduce"}}[5m]) '
            f'* on (instance) group_left() (rmsjob_info{{jobid="{jobid}"}}))'
        )
        subtests["test_st04_allreduce_table"] = (
            {"status": "PASS"}
            if _query_vm(tsdb["url"], ar_expr)
            else {"status": "FAIL", "reason": f"empty AllReduce table PromQL: {ar_expr}"}
        )
        if not gather.is_file() or gather_rc is None:
            subtests["test_st04_allgather_table"] = {"status": "SKIP", "reason": "all_gather_perf missing"}
        else:
            ag_expr = (
                f"sum by (datatype, size_bucket, comm_size) ("
                f'last_over_time(omnistat_rccl_collective_count{{collective="AllGather"}}[5m]) '
                f'* on (instance) group_left() (rmsjob_info{{jobid="{jobid}"}}))'
            )
            subtests["test_st04_allgather_table"] = (
                {"status": "PASS"}
                if _query_vm(tsdb["url"], ag_expr)
                else {"status": "FAIL", "reason": f"empty AllGather table PromQL: {ag_expr}"}
            )
    return {"status": "PASS", "subtests": subtests}


def _action_st02_dual(rocm: Path, prep: dict[str, Path], workdir: Path, *, disable_rccl: bool) -> dict[str, Any]:
    venv, trace_lib, vm_bin = prep["venv"], prep["trace_lib"], prep["vm_binary"]
    feats = _detect_features(venv)
    if not feats["kernel"]:
        raise FailTestError("pinned Omnistat 1.16 wheel has no kernel-trace collector")
    if not disable_rccl and not feats["rccl"]:
        raise FailTestError("pinned Omnistat 1.16 wheel has no RCCL trace collector")
    env = _base_env(venv, rocm)
    allreduce = _require_gpu_rccl(rocm, env)
    use_ids = _visible_gpu_ids(rocm, env)[:2]
    cport = _free_port()
    jobid = "st02norccl" if disable_rccl else "st02both"
    with _ephemeral_vm(workdir, jobid, vm_bin) as tsdb:
        cfg = _write_config(
            workdir / f"{jobid}.ini",
            rocm=rocm,
            collector_port=cport,
            vm_host=tsdb["host"],
            vm_port=tsdb["port"],
            enable_rccl=True,
            enable_kernel=True,
            job_detection_file=str(workdir / f"{jobid}_rmsjobinfo"),
        )
        run_env = dict(env, OMNISTAT_CONFIG=str(cfg), HIP_VISIBLE_DEVICES=",".join(use_ids))
        work = workdir / jobid
        with _localjob(venv, cfg, jobid, work, cport, run_env, workdir / f"{jobid}-s.log", workdir / f"{jobid}-e.log"):
            wl = dict(
                run_env,
                ROCP_TOOL_LIBRARIES=str(trace_lib),
                OMNISTAT_TRACE_LOG_LEVEL="info",
                OMNISTAT_TRACE_ENDPOINT_PORT=str(cport),
                OMNISTAT_TRACE_MAX_INTERVAL="2",
            )
            if disable_rccl:
                wl["OMNISTAT_TRACE_DISABLE_RCCL"] = "1"
            _run_rccl(allreduce, wl, work, workdir / f"{jobid}-rccl.log", gpus=len(use_ids))
            rccl = [] if disable_rccl else _wait_query(tsdb["url"], "omnistat_rccl_collective_count")
            kern = _wait_query(tsdb["url"], "omnistat_kernel_dispatch_count") or _query_vm(
                tsdb["url"], "omnistat_kernel_count"
            )
    if not disable_rccl and not rccl:
        raise FailTestError(f"dual-stream: missing RCCL TSDB series for job {jobid}")
    if not kern:
        raise FailTestError(f"kernel TSDB series missing for job {jobid}")
    return {"status": "PASS"}


def _action_st02_system_mode(rocm: Path, prep: dict[str, Path], workdir: Path) -> dict[str, Any]:
    venv = prep["venv"]
    if not _detect_features(venv)["rccl"]:
        raise FailTestError("pinned Omnistat 1.16 wheel has no RCCL trace collector")
    if not Path("/dev/kfd").exists():
        raise SkipTestError("no /dev/kfd (platform)")
    cport = _free_port()
    cfg = _write_config(
        workdir / "st02sys.ini",
        rocm=rocm,
        collector_port=cport,
        vm_host="127.0.0.1",
        vm_port=9,
        enable_rccl=True,
        enable_kernel=True,
    )
    mon = venv / "bin" / "omnistat-monitor"
    if not mon.is_file():
        raise FailTestError("omnistat-monitor missing from pinned 1.16 wheel")
    env = dict(_base_env(venv, rocm), OMNISTAT_CONFIG=str(cfg))
    with (workdir / "st02-monitor.log").open("w") as log_file:
        proc = subprocess.Popen(
            [str(venv / "bin" / "python3"), str(mon), "--configfile", str(cfg)],
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    try:
        if not _wait_http(f"http://127.0.0.1:{cport}/metrics", timeout=25.0):
            raise FailTestError("system-mode omnistat-monitor did not serve /metrics")
        text = _urlopen_noproxy(f"http://127.0.0.1:{cport}/metrics", timeout=5.0).read().decode()
        rccl_lines = [ln for ln in text.splitlines() if ln.startswith("omnistat_rccl_")]
        if rccl_lines:
            raise FailTestError(f"system-mode enable_rccl_trace=True emitted RCCL series: {rccl_lines[:5]}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    return {"status": "PASS"}


def _action_st03_device_mask(rocm: Path, prep: dict[str, Path], workdir: Path) -> dict[str, Any]:
    venv, trace_lib, vm_bin = prep["venv"], prep["trace_lib"], prep["vm_binary"]
    if not _detect_features(venv)["rccl"]:
        raise FailTestError("pinned Omnistat 1.16 wheel has no RCCL trace collector")
    env = _base_env(venv, rocm)
    allreduce = _require_gpu_rccl(rocm, env)
    gpu_ids = _visible_gpu_ids(rocm, env)
    if len(gpu_ids) < 2:
        raise SkipTestError(f"need >=2 visible GPUs to mask devices (found {gpu_ids})")
    visible = gpu_ids[1]
    hidden = {gpu_ids[0], *gpu_ids[2:]}
    cport = _free_port()
    jobid = "st03"
    with _ephemeral_vm(workdir, jobid, vm_bin) as tsdb:
        cfg = _write_config(
            workdir / "st03.ini",
            rocm=rocm,
            collector_port=cport,
            vm_host=tsdb["host"],
            vm_port=tsdb["port"],
            enable_rccl=True,
            job_detection_file=str(workdir / "st03_rmsjobinfo"),
        )
        run_env = dict(env, OMNISTAT_CONFIG=str(cfg), HIP_VISIBLE_DEVICES=visible)
        run_env.pop("ROCR_VISIBLE_DEVICES", None)
        run_env.pop("CUDA_VISIBLE_DEVICES", None)
        work = workdir / jobid
        with _localjob(venv, cfg, jobid, work, cport, run_env, workdir / "st03-s.log", workdir / "st03-e.log"):
            wl = dict(
                run_env,
                ROCP_TOOL_LIBRARIES=str(trace_lib),
                OMNISTAT_TRACE_LOG_LEVEL="info",
                OMNISTAT_TRACE_ENDPOINT_PORT=str(cport),
            )
            _run_rccl(allreduce, wl, work, workdir / "st03-allreduce.log", gpus=1)
            rows = _wait_query(tsdb["url"], "omnistat_rccl_collective_count")
    if not rows:
        raise FailTestError(f"no RCCL series in dedicated TSDB after masked AllReduce (visible={visible})")
    cards = set()
    for row in rows:
        try:
            if float(row["value"][1]) > 0:
                cards.add(row["metric"].get("card", ""))
        except (IndexError, TypeError, ValueError):
            continue
    if not cards:
        raise FailTestError(f"no positive RCCL counts for masked job {jobid}")
    if cards & hidden:
        raise FailTestError(f"hidden GPUs participated in collectives {cards & hidden} (visible={visible})")
    if len(cards) != 1 or cards not in ({visible}, {"0"}):
        raise FailTestError(f"participating cards {cards} do not match visible GPU {visible}")
    return {"status": "PASS"}


def _cleanup_st05_netns() -> None:
    for addr in ST05_IPS.values():
        _run(["sudo", "-n", "ip", "route", "del", f"{addr}/32"], capture_output=True)
    _run(["sudo", "-n", "ip", "netns", "del", ST05_NETNS], capture_output=True)
    _run(["sudo", "-n", "ip", "link", "del", ST05_VETH_HOST], capture_output=True)


def _setup_st05_netns() -> None:
    if shutil.which("sudo") is None or shutil.which("curl") is None:
        raise SkipTestError("ST-05 needs passwordless sudo and curl (platform)")
    if _run(["sudo", "-n", "true"], capture_output=True).returncode != 0:
        raise SkipTestError("ST-05 needs passwordless sudo for a private netns (platform)")
    _cleanup_st05_netns()
    ns = ["sudo", "-n", "ip", "netns", "exec", ST05_NETNS]
    addns = _run(["sudo", "-n", "ip", "netns", "add", ST05_NETNS], capture_output=True, text=True)
    if addns.returncode != 0:
        raise SkipTestError(f"cannot create netns {ST05_NETNS}: {addns.stderr}")
    _run(["sudo", "-n", "ip", "link", "add", ST05_VETH_HOST, "type", "veth", "peer", "name", ST05_VETH_NS], check=True)
    _run(["sudo", "-n", "ip", "link", "set", ST05_VETH_NS, "netns", ST05_NETNS], check=True)
    _run(["sudo", "-n", "ip", "addr", "add", f"{ST05_HOST_IP}/24", "dev", ST05_VETH_HOST], check=True)
    _run(["sudo", "-n", "ip", "link", "set", ST05_VETH_HOST, "up"], check=True)
    _run([*ns, "ip", "addr", "add", f"{ST05_NS_IP}/24", "dev", ST05_VETH_NS], check=True)
    _run([*ns, "ip", "link", "set", ST05_VETH_NS, "up"], check=True)
    _run([*ns, "ip", "link", "set", "lo", "up"], check=True)
    _run([*ns, "ip", "route", "add", "default", "via", ST05_HOST_IP], capture_output=True)
    for iface in ("all", "default", ST05_VETH_HOST):
        _run(["sudo", "-n", "sysctl", "-w", f"net.ipv4.conf.{iface}.rp_filter=0"], capture_output=True)
    for addr in ST05_IPS.values():
        add = _run([*ns, "ip", "addr", "add", f"{addr}/32", "dev", ST05_VETH_NS], capture_output=True, text=True)
        if add.returncode != 0:
            raise SkipTestError(f"could not add {addr} on {ST05_VETH_NS}: {add.stderr}")
        _run(["sudo", "-n", "ip", "route", "replace", f"{addr}/32", "via", ST05_NS_IP, "dev", ST05_VETH_HOST])


def _curl_from_netns(src_ip: str, url: str) -> tuple[int, str]:
    curl_bin = shutil.which("curl") or "curl"
    cmd = [
        "sudo",
        "-n",
        "ip",
        "netns",
        "exec",
        ST05_NETNS,
        curl_bin,
        "-sS",
        "-o",
        "-",
        "-w",
        "%{http_code}",
        "--interface",
        src_ip,
        "--max-time",
        "10",
        "--noproxy",
        "*",
        url,
    ]
    proc = _run(cmd, capture_output=True, text=True)
    body = proc.stdout or ""
    if len(body) >= 3 and body[-3:].isdigit():
        return int(body[-3:]), body[:-3]
    return proc.returncode, body + (proc.stderr or "")


def _action_st05_allowed_ips(rocm: Path, prep: dict[str, Path], workdir: Path) -> dict[str, Any]:
    venv = prep["venv"]
    mon = venv / "bin" / "omnistat-monitor"
    if not mon.is_file():
        raise FailTestError("omnistat-monitor missing from pinned 1.16 wheel")
    _setup_st05_netns()
    try:
        cport = _free_port()
        cfg = _write_config(
            workdir / "st05.ini",
            rocm=rocm,
            collector_port=cport,
            vm_host="127.0.0.1",
            vm_port=9,
            enable_rccl=False,
            enable_kernel=False,
            enable_amd_smi=False,
            enable_network=False,
            allowed_ips=f"127.0.0.1, {ST05_IPS['allow']}",
        )
        env = dict(_base_env(venv, rocm), OMNISTAT_CONFIG=str(cfg))
        with (workdir / "st05-monitor.log").open("w") as log_file:
            proc = subprocess.Popen(
                [str(venv / "bin" / "python3"), str(mon), "--configfile", str(cfg)],
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
        try:
            if not _wait_http(f"http://127.0.0.1:{cport}/metrics", timeout=30.0):
                raise FailTestError("omnistat-monitor did not serve /metrics for allowed_ips probe")
            url = f"http://{ST05_HOST_IP}:{cport}/metrics"
            code_allow, body_allow = _curl_from_netns(ST05_IPS["allow"], url)
            code_neigh, body_neigh = _curl_from_netns(ST05_IPS["neigh"], url)
            code_prefix, body_prefix = _curl_from_netns(ST05_IPS["prefix"], url)
            if code_allow not in (200, 403) and code_allow < 100:
                raise SkipTestError(
                    f"could not curl from netns {ST05_NETNS}: code={code_allow} body={body_allow[-200:]}"
                )
            if code_allow != 200:
                raise FailTestError(
                    f"exact allow {ST05_IPS['allow']} got {code_allow}, expected 200: {body_allow[-200:]}"
                )
            if code_neigh != 403:
                raise FailTestError(f"neighbor {ST05_IPS['neigh']} got {code_neigh}, expected 403: {body_neigh[-200:]}")
            if code_prefix != 403:
                raise FailTestError(
                    f"prefix {ST05_IPS['prefix']} got {code_prefix}, expected 403: {body_prefix[-200:]}"
                )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
    finally:
        _cleanup_st05_netns()
    return {"status": "PASS"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rocm", required=True)
    parser.add_argument(
        "--action",
        required=True,
        choices=(
            "prepare",
            "st01_st04",
            "st02_both",
            "st02_no_rccl",
            "st02_system_mode",
            "st03_device_mask",
            "st05_allowed_ips",
        ),
    )
    args = parser.parse_args()
    try:
        rocm = _discover_rocm(args.rocm)
        prep = _prepare(rocm)
        if args.action == "prepare":
            report: dict[str, Any] = {"status": "PASS"}
        else:
            with tempfile.TemporaryDirectory(prefix="omnistat_st_") as tmp:
                workdir = Path(tmp)
                if args.action == "st01_st04":
                    report = _action_st01_st04(rocm, prep, workdir)
                elif args.action == "st02_both":
                    report = _action_st02_dual(rocm, prep, workdir, disable_rccl=False)
                elif args.action == "st02_no_rccl":
                    report = _action_st02_dual(rocm, prep, workdir, disable_rccl=True)
                elif args.action == "st02_system_mode":
                    report = _action_st02_system_mode(rocm, prep, workdir)
                elif args.action == "st03_device_mask":
                    report = _action_st03_device_mask(rocm, prep, workdir)
                else:
                    report = _action_st05_allowed_ips(rocm, prep, workdir)
    except SkipTestError as exc:
        report = {"status": "SKIP", "reason": str(exc)}
    except FailTestError as exc:
        report = {"status": "FAIL", "reason": str(exc)}
    except Exception as exc:  # pylint: disable=broad-exception-caught
        report = {"status": "FAIL", "reason": f"{type(exc).__name__}: {exc}"}
    print(f"{RESULT_PREFIX}{json.dumps(report)}", flush=True)
    return 0 if report.get("status") in ("PASS", "SKIP") else 1


if __name__ == "__main__":
    sys.exit(main())

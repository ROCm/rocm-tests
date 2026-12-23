# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_vllm_torch_profiler.py -- TP-VLLM-01: vLLM torch profiler trace with rocprofiler-sdk on ROCm.

Validates the **ROCm vLLM container image** (its bundled ROCm, PyTorch, and
``rocprofiler-sdk``, rather than ``--rock-dir``) on a single ROCm GPU. Serves a
pinned chat model offline (``HF_HUB_OFFLINE=1``, reusing
``tests/e2e/profiler/_hf.py``) with vLLM's torch profiler enabled, drives
``vllm bench serve --profile`` against it, and validates that:

* ``vllm bench serve`` exits 0
* the server stays up during the benchmark and logs no segfault, abort, or worker death
* at least one non-empty worker trace file exists (excluding the API server frontend trace)
* the worker trace records positive-duration ``kernel`` events scaled to the workload
  (at least ``num_prompts * output_len`` kernel events)

The container's ROCm, HIP, PyTorch, vLLM, and ``librocprofiler-sdk`` versions, as
well as ``/proc/*/maps`` snapshots, are recorded in the verdict evidence for
reporting (``/proc/*/maps`` is informational only).

Container lifecycle (pull if missing, start with GPU passthrough and
``ROCR_VISIBLE_DEVICES`` isolation, ``docker exec``, and ``docker rm -f`` on
teardown) is handled by the framework's ``ContainerExecutor`` via
``@pytest.mark.container(...)``.

Markers: the ``tests/e2e/profiler`` profile supplies ``hw.gpu``,
``layer.debug_stack``, ``e2e.stack``, and ``os.linux``. This test declares
``ci.weekly``, ``runtime.medium``, and ``container``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os
import re
import shlex
import uuid

import pytest

from tests.common.profiler.verdict import (
    BLOCKED,
    FAIL,
    INFRA_ERROR,
    PASS,
    Finding,
    Verdict,
    conclude,
)
from tests.e2e.profiler._hf import (
    TINYLLAMA,
    blocked_reason,
    hub as hf_hub,
    missing as hf_missing,
    serve_args as hf_serve_args,
)
from tests.e2e.profiler.thirdpartytools.conftest import (
    VLLM_MODEL,
    resolve_vllm_image,
)

logger = logging.getLogger(__name__)

VLLM_DOCKER_IMAGE = resolve_vllm_image()
NUM_PROMPTS = 2
RANDOM_INPUT_LEN = 32
RANDOM_OUTPUT_LEN = 8
MIN_WORKER_KERNEL_EVENTS = NUM_PROMPTS * RANDOM_OUTPUT_LEN


def _render_group_flag() -> str:
    """Return a ``--group-add`` flag for the Docker host's render group, by numeric GID.

    Docker resolves group *names* against the image's ``/etc/group``, and the ROCm vLLM
    image has no ``render`` group, so the numeric GID is passed instead. Uses
    ``VLLM_RENDER_GID`` when set; otherwise evaluates ``stat`` on the target Docker host
    (works for both local and ``--remote-node`` runs) and omits the flag if absent.
    """
    gid = os.environ.get("VLLM_RENDER_GID", "").strip()
    if gid:
        return f"--group-add={shlex.quote(gid)}"
    return '$(gid=$(stat -c %g /dev/dri/renderD128 2>/dev/null); [ -n "$gid" ] && echo "--group-add=$gid")'


def _hf_cache_mount_flag() -> str:
    """Mount the area's Hugging Face hub cache (``ROCM_TEST_PROFILER_HF_HUB`` or default)."""
    hub_dir = hf_hub()
    if hub_dir:
        return f"-v {shlex.quote(hub_dir)}:/root/.cache/huggingface/hub"
    return '-v "$HOME/.cache/huggingface:/root/.cache/huggingface"'


_CONTAINER_EXTRA_FLAGS = " ".join(
    (
        '--entrypoint=""',
        _render_group_flag(),
        "--cap-add=SYS_PTRACE",
        "--security-opt seccomp=unconfined",
        _hf_cache_mount_flag(),
    )
)

CRASH_RE = re.compile(
    r"segmentation fault|core dumped|SIGSEGV|SIGABRT|"
    r"Fatal Python error|died unexpectedly|"
    r"terminate called after throwing",
    re.IGNORECASE,
)
GFX_RE = re.compile(r"Name:\s*(gfx[0-9a-f]+)")

_PY_PREFLIGHT = r"""
import glob, json, os, pathlib, shutil
out = {}
try:
    import torch
    out["torch"] = torch.__version__
    out["hip"] = str(getattr(torch.version, "hip", None))
    out["cuda_available"] = bool(torch.cuda.is_available())
    if out["cuda_available"]:
        out["device"] = torch.cuda.get_device_name(0)
except Exception as exc:
    out["torch_error"] = repr(exc)
try:
    import vllm
    out["vllm"] = vllm.__version__
except Exception as exc:
    out["vllm_error"] = repr(exc)
rocm_path = os.environ.get("ROCM_PATH") or "/opt/rocm"
ver_file = pathlib.Path(rocm_path) / ".info" / "version"
out["rocm_version"] = ver_file.read_text().strip() if ver_file.is_file() else ""
roots = [rocm_path, "/opt/rocm", "/usr/lib", "/usr/lib64", "/usr/local/lib", "/usr/lib/x86_64-linux-gnu"]
sdk_libs = []
for root in roots:
    for pat in (
        f"{root}/lib/librocprofiler-sdk.so*",
        f"{root}/lib64/librocprofiler-sdk.so*",
        f"{root}/librocprofiler-sdk.so*",
    ):
        sdk_libs.extend(glob.glob(pat))
out["sdk_libs"] = sorted(set(sdk_libs))
out["vllm_bin"] = shutil.which("vllm") or ""
print("PREFLIGHT_JSON " + json.dumps(out))
"""

_PY_SUMMARIZE_TRACES = r"""
import gzip, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
traces = sorted(p for p in root.rglob("*") if p.is_file() and "trace" in p.name and p.stat().st_size > 0)
categories = set()
tracks = {}
worker_tracks = {}
worker_traces = []
example = ""
for path in traces:
    rel = str(path.relative_to(root))
    is_worker = "async_llm" not in path.name.lower()
    if is_worker:
        worker_traces.append(rel)
    try:
        raw = path.read_bytes()
        if raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        data = json.loads(raw.decode("utf-8", "replace"))
    except Exception as exc:
        categories.add(f"{path.name}: unreadable ({exc.__class__.__name__})")
        continue
    events = data.get("traceEvents", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    for ev in events:
        if not isinstance(ev, dict):
            continue
        cat = ev.get("cat")
        if cat:
            categories.add(str(cat))
        if str(cat or "").lower() != "kernel":
            continue
        try:
            dur = float(ev.get("dur") or 0)
        except (TypeError, ValueError):
            dur = 0.0
        if dur <= 0:
            continue
        key = f"{ev.get('pid')}:{ev.get('tid')}"
        name = str(ev.get("name", ""))
        if not example:
            example = name
        tracks[key] = tracks.get(key, 0) + 1
        if is_worker:
            worker_tracks[key] = worker_tracks.get(key, 0) + 1
print(json.dumps({
    "trace_names": [str(p.relative_to(root)) for p in traces],
    "worker_trace_names": worker_traces,
    "categories": sorted(categories),
    "kernel_tracks": len(tracks),
    "kernel_events": sum(tracks.values()),
    "worker_kernel_tracks": len(worker_tracks),
    "worker_kernel_events": sum(worker_tracks.values()),
    "example_kernel": example,
}))
"""


@dataclass
class MapsSnapshot:
    sdk: list[str] = field(default_factory=list)
    roctracer: list[str] = field(default_factory=list)


@dataclass
class TraceSummary:
    trace_names: list[str] = field(default_factory=list)
    worker_trace_names: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    kernel_tracks: int = 0
    kernel_events: int = 0
    worker_kernel_tracks: int = 0
    worker_kernel_events: int = 0
    example_kernel: str = ""


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default


def _is_dry_run_output(text: str | None) -> bool:
    return "DRY_RUN=1" in (text or "")


def profiler_config(profile_dir: str) -> str:
    """Build the JSON string for ``vllm serve --profiler-config``."""
    return json.dumps(
        {
            "profiler": "torch",
            "torch_profiler_dir": profile_dir,
            "torch_profiler_activities": ["CPU", "CUDA"],
            "torch_profiler_dump_cuda_time_total": True,
        },
        separators=(",", ":"),
    )


def find_crash_lines(serve_log: str, bench_log: str) -> list[str]:
    """Scan server and benchmark logs for crash signatures."""
    hits: list[str] = []
    for name, content in (("vllm-serve.log", serve_log), ("bench.log", bench_log)):
        for line in content.splitlines():
            if CRASH_RE.search(line):
                hits.append(f"{name}: {line.strip()}")
    return hits


def build_verdict(
    phase: str,
    bench_exit: int | None,
    timed_out: bool,
    server_died: bool,
    serve_log: str,
    bench_log: str,
    trace_summary: TraceSummary,
    maps: MapsSnapshot,
    image_info: dict[str, object],
    min_kernel_events: int = MIN_WORKER_KERNEL_EVENTS,
) -> Verdict:
    """Evaluate TP-VLLM-01 criteria and return a profiler ``Verdict``."""
    evidence = {
        "image": VLLM_DOCKER_IMAGE,
        "image_info": image_info,
        "phase": phase,
        "bench_exit": bench_exit,
        "timed_out": timed_out,
        "server_died": server_died,
        "trace_names": trace_summary.trace_names,
        "worker_trace_names": trace_summary.worker_trace_names,
        "worker_kernel_tracks": trace_summary.worker_kernel_tracks,
        "worker_kernel_events": trace_summary.worker_kernel_events,
        "min_worker_kernel_events": min_kernel_events,
        "example_kernel": trace_summary.example_kernel,
        "maps_sdk_pids": maps.sdk,
        "maps_roctracer_pids": maps.roctracer,
    }
    reported = [
        (
            f"image={VLLM_DOCKER_IMAGE} rocm={image_info.get('rocm_version') or 'unknown'} "
            f"hip={image_info.get('hip')} torch={image_info.get('torch')} "
            f"vllm={image_info.get('vllm')} sdk_libs={len(image_info.get('sdk_libs', []))}"
        ),
        f"maps (info only): sdk_pids={maps.sdk} roctracer_pids={maps.roctracer}",
    ]

    if phase == "health":
        crashes = find_crash_lines(serve_log, bench_log)
        if crashes:
            evidence["serve_log_tail"] = serve_log[-2000:]
            return Verdict(
                FAIL,
                findings=[Finding("health", "crash", crashes[0])],
                reported=reported,
                evidence=evidence,
            )
        why = "timed out waiting for /health" if timed_out else "exited before /health was ready"
        return Verdict(
            INFRA_ERROR,
            reason=f"vllm serve {why}\n--- vllm-serve.log (tail) ---\n{serve_log[-2000:]}",
            reported=reported,
            evidence=evidence,
        )

    findings: list[Finding] = []
    if timed_out:
        findings.append(Finding("bench", "timeout", "vllm bench serve timed out"))
    elif server_died:
        findings.append(Finding("bench", "server_died", "vllm serve exited during the benchmark"))
    elif bench_exit is None:
        findings.append(Finding("bench", "exit_code", "vllm bench serve exit code was not recorded"))
    elif bench_exit != 0:
        findings.append(Finding("bench", "exit_code", f"vllm bench serve exited with {bench_exit}"))

    crashes = find_crash_lines(serve_log, bench_log)
    if crashes:
        findings.append(Finding("logs", "crash", crashes[0]))

    if not trace_summary.worker_trace_names:
        findings.append(
            Finding(
                "trace",
                "worker_trace",
                f"no non-empty worker trace file (all traces: {trace_summary.trace_names})",
            )
        )
    elif trace_summary.worker_kernel_events < min_kernel_events:
        listed = ", ".join(trace_summary.categories) if trace_summary.categories else "none"
        findings.append(
            Finding(
                "trace",
                "worker_kernels",
                f"worker trace has {trace_summary.worker_kernel_events} kernel events "
                f"(expected >= {min_kernel_events}; categories: {listed})",
            )
        )

    if findings:
        evidence["serve_log_tail"] = serve_log[-2000:]
        evidence["bench_log_tail"] = bench_log[-2000:]
        return Verdict(FAIL, findings=findings, reported=reported, evidence=evidence)

    return Verdict(PASS, reported=reported, evidence=evidence)


def _preflight(target_executor) -> dict[str, object] | None:
    """Verify ROCm GPU, vLLM, torch CUDA availability, and librocprofiler-sdk.

    Returns ``None`` in DryRun mode; raises BLOCKED/INFRA_ERROR via ``conclude``
    on environment problems; returns the container runtime info dict on success.
    """
    rocm_res = target_executor.run("rocminfo", timeout=120.0)
    if _is_dry_run_output(rocm_res.stdout):
        return None
    if not rocm_res.ok:
        conclude(
            Verdict(
                BLOCKED,
                reason=f"rocminfo failed in container (exit {rocm_res.exit_code}): "
                f"{(rocm_res.stderr or rocm_res.stdout)[-500:]}",
            ),
            {},
        )
    if not GFX_RE.findall(rocm_res.stdout or ""):
        conclude(Verdict(BLOCKED, reason="rocminfo reports no gfx GPU in this container"), {})

    probe_res = target_executor.run(f"python3 -c {shlex.quote(_PY_PREFLIGHT)}", timeout=300.0)
    match = re.search(r"^PREFLIGHT_JSON (.*)$", probe_res.stdout or "", re.MULTILINE)
    if not match:
        conclude(
            Verdict(
                INFRA_ERROR,
                reason=f"unable to probe Python/vLLM environment: {(probe_res.stdout or probe_res.stderr)[-500:]}",
            ),
            {},
        )
    data = json.loads(match.group(1))
    if data.get("torch_error"):
        conclude(Verdict(INFRA_ERROR, reason=f"torch does not import in container: {data['torch_error']}"), {})
    if data.get("vllm_error"):
        conclude(Verdict(INFRA_ERROR, reason=f"vllm does not import in container: {data['vllm_error']}"), {})
    if not data.get("cuda_available"):
        conclude(
            Verdict(
                BLOCKED,
                reason="torch.cuda.is_available() is false; ensure /dev/kfd, /dev/dri, and video/render group access",
            ),
            {},
        )
    if not data.get("sdk_libs"):
        conclude(
            Verdict(
                INFRA_ERROR,
                reason="librocprofiler-sdk was not found in container; image cannot profile through rocprofiler-sdk",
            ),
            {},
        )
    if not data.get("vllm_bin"):
        conclude(Verdict(INFRA_ERROR, reason="the vllm command is not on PATH in the container"), {})
    logger.info(
        "Preflight OK: image=%s rocm=%s vllm=%s torch=%s hip=%s device=%s sdk_libs=%s",
        VLLM_DOCKER_IMAGE,
        data.get("rocm_version"),
        data.get("vllm"),
        data.get("torch"),
        data.get("hip"),
        data.get("device"),
        data.get("sdk_libs"),
    )
    return data


def _build_runner_script(
    work_dir: str,
    model: str,
    revision: str,
    port: int,
    health_timeout: int,
    bench_timeout: int,
    flush_timeout: int,
    stop_timeout: int,
) -> str:
    """Return a self-contained bash script that runs serve (offline) + bench + /proc maps scan."""
    profile_dir = f"{work_dir}/vllm-profile"
    cfg_json = profiler_config(profile_dir)
    q_work = shlex.quote(work_dir)
    q_prof = shlex.quote(profile_dir)
    q_model = shlex.quote(model)
    q_cfg = shlex.quote(cfg_json)
    rev_flags = " ".join(shlex.quote(arg) for arg in hf_serve_args(revision))
    return f"""set -u
unset LD_PRELOAD ROCP_TOOL_LIBRARIES ROCPROFILER_REGISTER_FORCE_LOAD
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
WORK={q_work}
PROF={q_prof}
PORT={port}
mkdir -p "$PROF"
rm -f "$WORK/vllm-serve.log" "$WORK/vllm-serve-run.log" "$WORK/bench.log" \\
    "$WORK/maps_sdk.txt" "$WORK/maps_roctracer.txt" "$WORK/status.json"

start_server() {{
    local use_cfg="$1"
    : > "$WORK/vllm-serve.log"
    if [ "$use_cfg" = "1" ]; then
        vllm serve {q_model} {rev_flags} --host 127.0.0.1 --tensor-parallel-size 1 --max-model-len 512 \\
            --enforce-eager --port "$PORT" --profiler-config {q_cfg} >> "$WORK/vllm-serve.log" 2>&1 &
    else
        VLLM_TORCH_PROFILER_DIR="$PROF" vllm serve {q_model} {rev_flags} --host 127.0.0.1 \\
            --tensor-parallel-size 1 --max-model-len 512 --enforce-eager --port "$PORT" \\
            >> "$WORK/vllm-serve.log" 2>&1 &
    fi
    SERVER_PID=$!
}}

wait_healthy() {{
    local deadline=$(( $(date +%s) + {health_timeout} ))
    while [ "$(date +%s)" -lt "$deadline" ]; do
        if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=5)" \\
            >/dev/null 2>&1; then
            return 0
        fi
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            return 2
        fi
        sleep 5
    done
    return 1
}}

scan_maps() {{
    for f in /proc/[0-9]*/maps; do
        pid="${{f#/proc/}}"
        pid="${{pid%/maps}}"
        [ "$pid" = "$$" ] && continue
        grep -Eq "/librocprofiler-sdk\\.so(\\.|$)" "$f" 2>/dev/null && echo "$pid" >> "$WORK/maps_sdk.txt"
        grep -Eq "/libroctracer" "$f" 2>/dev/null && echo "$pid" >> "$WORK/maps_roctracer.txt"
    done
}}

cleanup() {{
    if [ -n "${{SERVER_PID:-}}" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -INT "$SERVER_PID" 2>/dev/null || true
        local stop_dl=$(( $(date +%s) + {stop_timeout} ))
        while [ "$(date +%s)" -lt "$stop_dl" ] && kill -0 "$SERVER_PID" 2>/dev/null; do
            sleep 2
        done
        kill -9 "$SERVER_PID" 2>/dev/null || true
    fi
}}
trap cleanup EXIT

start_server 1
wait_healthy
RC=$?
if [ "$RC" -ne 0 ]; then
    if [ "$RC" = "2" ] && grep -Eiq "unrecognized arguments:.*profiler-config|no such option: --profiler-config" \\
        "$WORK/vllm-serve.log"; then
        start_server 0
        wait_healthy
        RC=$?
    fi
    if [ "$RC" -ne 0 ]; then
        cp -f "$WORK/vllm-serve.log" "$WORK/vllm-serve-run.log" 2>/dev/null || true
        if [ "$RC" = "1" ]; then
            echo '{{"phase":"health","bench_exit":null,"timed_out":true,"server_died":false}}' > "$WORK/status.json"
        else
            echo '{{"phase":"health","bench_exit":null,"timed_out":false,"server_died":true}}' > "$WORK/status.json"
        fi
        exit 0
    fi
fi

vllm bench serve --backend openai --base-url "http://127.0.0.1:$PORT" --model {q_model} \\
    --dataset-name random --random-input-len {RANDOM_INPUT_LEN} --random-output-len {RANDOM_OUTPUT_LEN} \\
    --num-prompts {NUM_PROMPTS} --profile > "$WORK/bench.log" 2>&1 &
BENCH_PID=$!

BENCH_DL=$(( $(date +%s) + {bench_timeout} ))
TIMED_OUT=false
SERVER_DIED=false
while kill -0 "$BENCH_PID" 2>/dev/null; do
    scan_maps
    if [ "$(date +%s)" -ge "$BENCH_DL" ]; then
        TIMED_OUT=true
        kill -9 "$BENCH_PID" 2>/dev/null || true
        break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        SERVER_DIED=true
        kill -9 "$BENCH_PID" 2>/dev/null || true
        break
    fi
    sleep 2
done

if [ "$TIMED_OUT" = "false" ] && [ "$SERVER_DIED" = "false" ]; then
    wait "$BENCH_PID"
    BENCH_EXIT=$?
    FLUSH_DL=$(( $(date +%s) + {flush_timeout} ))
    PREV=""
    while [ "$(date +%s)" -lt "$FLUSH_DL" ]; do
        CUR=$(find "$PROF" -type f -name '*trace*' -size +0c -printf '%p:%s\\n' 2>/dev/null | sort)
        if [ -n "$CUR" ] && [ "$CUR" = "$PREV" ]; then
            break
        fi
        PREV="$CUR"
        sleep 5
    done
else
    BENCH_EXIT="null"
fi
scan_maps
cp -f "$WORK/vllm-serve.log" "$WORK/vllm-serve-run.log" 2>/dev/null || true
cleanup
SERVER_PID=""
printf '{{"phase":"bench","bench_exit":%s,"timed_out":%s,"server_died":%s}}\\n' \\
    "$BENCH_EXIT" "$TIMED_OUT" "$SERVER_DIED" > "$WORK/status.json"
"""


def _collect_trace_summary(target_executor, profile_dir: str) -> TraceSummary:
    res = target_executor.run(
        f"python3 -c {shlex.quote(_PY_SUMMARIZE_TRACES)} {shlex.quote(profile_dir)}",
        timeout=120.0,
    )
    if not res.ok or not (res.stdout or "").strip():
        conclude(
            Verdict(
                INFRA_ERROR,
                reason=f"failed to summarize traces in {profile_dir}: {(res.stderr or res.stdout)[-500:]}",
            ),
            {},
        )
    raw = json.loads(res.stdout.strip().splitlines()[-1])
    return TraceSummary(
        trace_names=list(raw.get("trace_names", [])),
        worker_trace_names=list(raw.get("worker_trace_names", [])),
        categories=list(raw.get("categories", [])),
        kernel_tracks=int(raw.get("kernel_tracks", 0)),
        kernel_events=int(raw.get("kernel_events", 0)),
        worker_kernel_tracks=int(raw.get("worker_kernel_tracks", 0)),
        worker_kernel_events=int(raw.get("worker_kernel_events", 0)),
        example_kernel=str(raw.get("example_kernel", "")),
    )


@pytest.mark.ci.weekly
@pytest.mark.runtime.medium
@pytest.mark.container(image=VLLM_DOCKER_IMAGE, ipc="host", extra_run_flags=_CONTAINER_EXTRA_FLAGS)
def test_vllm_torch_profiler_rocprofiler_sdk(
    require_docker,
    target_executor,
    vllm_model_spec: tuple[str, str],
):
    """TP-VLLM-01: vLLM torch profiler records worker GPU kernels in the ROCm vLLM container image.

    Validates the ROCm vLLM container image (its bundled ROCm, PyTorch, and
    ``rocprofiler-sdk``) on a single framework-allocated GPU. Loads the pinned
    model offline from the node's Hugging Face cache (``HF_HUB_OFFLINE=1``),
    starts ``vllm serve`` with the torch profiler enabled, runs
    ``vllm bench serve --profile``, and verifies that the worker trace contains
    positive-duration ``kernel`` events scaled to the workload.
    """
    image_info = _preflight(target_executor)
    if image_info is None:
        return

    model_id, revision = vllm_model_spec
    model_obj = VLLM_MODEL if os.environ.get("VLLM_TEST_MODEL") else TINYLLAMA
    miss = hf_missing(lambda cmd: target_executor.run(cmd, timeout=60.0), (model_obj,))
    if miss:
        conclude(Verdict(BLOCKED, reason=blocked_reason(miss)), {})

    port = _env_int("VLLM_TEST_PORT", 8000)
    health_timeout = _env_int("VLLM_HEALTH_TIMEOUT", 1200)
    bench_timeout = _env_int("VLLM_BENCH_TIMEOUT", 600)
    flush_timeout = _env_int("VLLM_FLUSH_TIMEOUT", 120)
    stop_timeout = _env_int("VLLM_STOP_TIMEOUT", 120)
    run_timeout = float(health_timeout + bench_timeout + flush_timeout + stop_timeout + 120)

    work_dir = f"/tmp/tp-vllm-01-{uuid.uuid4().hex[:12]}"
    try:
        script = _build_runner_script(
            work_dir=work_dir,
            model=model_id,
            revision=revision,
            port=port,
            health_timeout=health_timeout,
            bench_timeout=bench_timeout,
            flush_timeout=flush_timeout,
            stop_timeout=stop_timeout,
        )
        run_res = target_executor.run(f"bash -c {shlex.quote(script)}", timeout=run_timeout)

        status_res = target_executor.run(f"cat {shlex.quote(work_dir)}/status.json", timeout=60.0)
        if not status_res.ok or not (status_res.stdout or "").strip():
            conclude(
                Verdict(
                    INFRA_ERROR,
                    reason=f"runner did not produce status.json (runner exit={run_res.exit_code}): "
                    f"{(run_res.stderr or run_res.stdout)[-1000:]}",
                ),
                {},
            )
        status = json.loads(status_res.stdout.strip().splitlines()[-1])

        serve_log = (
            target_executor.run(
                f"cat {shlex.quote(work_dir)}/vllm-serve-run.log 2>/dev/null "
                f"|| cat {shlex.quote(work_dir)}/vllm-serve.log",
                timeout=60.0,
            ).stdout
            or ""
        )
        bench_log = target_executor.run(f"cat {shlex.quote(work_dir)}/bench.log", timeout=60.0).stdout or ""

        sdk_raw = (
            target_executor.run(
                f"sort -un {shlex.quote(work_dir)}/maps_sdk.txt 2>/dev/null || true", timeout=60.0
            ).stdout
            or ""
        )
        roctracer_raw = (
            target_executor.run(
                f"sort -un {shlex.quote(work_dir)}/maps_roctracer.txt 2>/dev/null || true", timeout=60.0
            ).stdout
            or ""
        )
        maps = MapsSnapshot(
            sdk=[line.strip() for line in sdk_raw.splitlines() if line.strip()],
            roctracer=[line.strip() for line in roctracer_raw.splitlines() if line.strip()],
        )
        trace_summary = _collect_trace_summary(target_executor, f"{work_dir}/vllm-profile")

        verdict = build_verdict(
            phase=str(status.get("phase", "bench")),
            bench_exit=status.get("bench_exit"),
            timed_out=bool(status.get("timed_out")),
            server_died=bool(status.get("server_died")),
            serve_log=serve_log,
            bench_log=bench_log,
            trace_summary=trace_summary,
            maps=maps,
            image_info=image_info,
        )
        conclude(verdict, {})
    finally:
        target_executor.run(f"rm -rf {shlex.quote(work_dir)}", timeout=60.0)

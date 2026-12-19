# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""
test_vllm_torch_profiler.py -- TP-VLLM-01: vLLM torch profiler trace with rocprofiler-sdk on ROCm.

Serves a chat model on a single ROCm GPU inside the ROCm vLLM container with
vLLM's torch profiler enabled, drives ``vllm bench serve --profile`` against it,
and validates that:

* ``vllm bench serve`` exits 0
* the server stays up during the run and logs no segfault, abort, or worker death
* a non-empty worker trace file exists
* that trace has at least one kernel track (category ``kernel``, duration > 0)
* ``librocprofiler-sdk`` is mapped in a container process during the profile
  (failing if it is absent, including when only ``libroctracer`` is mapped)

Container lifecycle (pull if missing, start with GPU passthrough and
``ROCR_VISIBLE_DEVICES`` isolation, ``docker exec``, and ``docker rm -f`` on
teardown) is handled by the framework's ``ContainerExecutor`` via
``@pytest.mark.container(...)``.

Markers: the ``tests/e2e/profiler`` profile supplies ``hw.gpu``,
``layer.debug_stack``, ``e2e.stack``, and ``os.linux``. This test declares
``ci.nightly``, ``ci.weekly``, ``runtime.medium``, and ``container``.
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

from tests.e2e.profiler.rocprofiler_concurrent_3rdpartytools_tests.conftest import resolve_vllm_image

logger = logging.getLogger(__name__)

VLLM_DOCKER_IMAGE = resolve_vllm_image()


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


_CONTAINER_EXTRA_FLAGS = " ".join(
    (
        '--entrypoint=""',
        _render_group_flag(),
        "--cap-add=SYS_PTRACE",
        "--security-opt seccomp=unconfined",
        '-v "$HOME/.cache/huggingface:/root/.cache/huggingface"',
    )
)

CRASH_RE = re.compile(
    r"segmentation fault|core dumped|SIGSEGV|SIGABRT|"
    r"Fatal Python error|died unexpectedly|"
    r"terminate called after throwing",
    re.IGNORECASE,
)
HANG_RE = re.compile(r"queue_interposition", re.IGNORECASE)
GFX_RE = re.compile(r"Name:\s*(gfx[0-9a-f]+)")

_PY_PREFLIGHT = r"""
import glob, json, os, shutil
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
example = ""
for path in traces:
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
print(json.dumps({
    "trace_names": [str(p.relative_to(root)) for p in traces],
    "categories": sorted(categories),
    "kernel_tracks": len(tracks),
    "kernel_events": sum(tracks.values()),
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
    categories: list[str] = field(default_factory=list)
    kernel_tracks: int = 0
    kernel_events: int = 0
    example_kernel: str = ""


@dataclass
class Verdict:
    bench_exit: int | None
    hang: bool
    crash_lines: list[str]
    trace_names: list[str]
    kernel_events: int
    kernel_tracks: int
    example_kernel: str
    categories: list[str]
    sdk_pids: list[str]
    roctracer_pids: list[str]
    problems: list[str]

    @property
    def passed(self) -> bool:
        return not self.problems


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


def _check_bench_problems(
    bench_exit: int | None,
    timed_out: bool,
    server_died: bool,
    serve_log: str,
) -> list[str]:
    if timed_out:
        msg = (
            "FAIL bench did not finish (queue_interposition hang)"
            if HANG_RE.search(serve_log)
            else "FAIL bench timed out"
        )
        return [msg]
    if server_died:
        return ["FAIL server exited during the benchmark"]
    if bench_exit is None:
        return ["FAIL bench exit code was not recorded"]
    if bench_exit != 0:
        return [f"FAIL bench_exit={bench_exit}"]
    return []


def _check_trace_and_maps_problems(trace_summary: TraceSummary, maps: MapsSnapshot) -> list[str]:
    problems: list[str] = []
    if not trace_summary.trace_names:
        problems.append("FAIL no worker trace file")
    elif trace_summary.kernel_events == 0:
        listed = ", ".join(trace_summary.categories) if trace_summary.categories else "none"
        problems.append(f"FAIL trace has no kernel track (categories: {listed})")
    if maps.roctracer and not maps.sdk:
        problems.append(
            f"FAIL libroctracer was mapped and librocprofiler-sdk was not (pids: {', '.join(maps.roctracer)})"
        )
    elif not maps.sdk:
        problems.append("FAIL librocprofiler-sdk was not mapped during the profile")
    return problems


def judge(
    bench_exit: int | None,
    timed_out: bool,
    server_died: bool,
    serve_log: str,
    bench_log: str,
    trace_summary: TraceSummary,
    maps: MapsSnapshot,
) -> Verdict:
    """Evaluate all TP-VLLM-01 pass criteria and return a structured Verdict."""
    crashes = find_crash_lines(serve_log, bench_log)
    problems = _check_bench_problems(bench_exit, timed_out, server_died, serve_log)
    if crashes:
        problems.append("FAIL crash: " + crashes[0])
    problems.extend(_check_trace_and_maps_problems(trace_summary, maps))

    return Verdict(
        bench_exit=bench_exit,
        hang=timed_out,
        crash_lines=crashes,
        trace_names=trace_summary.trace_names,
        kernel_events=trace_summary.kernel_events,
        kernel_tracks=trace_summary.kernel_tracks,
        example_kernel=trace_summary.example_kernel,
        categories=trace_summary.categories,
        sdk_pids=maps.sdk,
        roctracer_pids=maps.roctracer,
        problems=problems,
    )


def _preflight(target_executor) -> bool:
    """Verify ROCm GPU, vLLM, torch CUDA availability, and librocprofiler-sdk.

    Returns True in DryRun mode (caller should return early), False for real runs.
    """
    rocm_res = target_executor.run("rocminfo", timeout=120.0)
    if _is_dry_run_output(rocm_res.stdout):
        return True
    if not rocm_res.ok:
        pytest.fail(f"rocminfo failed (exit {rocm_res.exit_code}): {(rocm_res.stderr or rocm_res.stdout)[-500:]}")
    if not GFX_RE.findall(rocm_res.stdout or ""):
        pytest.fail("rocminfo reports no gfx GPU in this container.")

    probe_res = target_executor.run(f"python3 -c {shlex.quote(_PY_PREFLIGHT)}", timeout=300.0)
    match = re.search(r"^PREFLIGHT_JSON (.*)$", probe_res.stdout or "", re.MULTILINE)
    if not match:
        pytest.fail(f"Unable to probe Python/vLLM environment: {(probe_res.stdout or probe_res.stderr)[-500:]}")
    data = json.loads(match.group(1))
    if data.get("vllm_error"):
        pytest.fail(f"vllm does not import in container: {data['vllm_error']}")
    if not data.get("cuda_available"):
        pytest.fail(
            "torch.cuda.is_available() is false. Ensure the container has "
            "/dev/kfd, /dev/dri, and video/render group access."
        )
    if not data.get("sdk_libs"):
        pytest.fail("librocprofiler-sdk was not found; image cannot profile through rocprofiler-sdk.")
    if not data.get("vllm_bin"):
        pytest.fail("the vllm command is not on PATH in the container.")
    logger.info(
        "Preflight OK: vllm=%s torch=%s hip=%s device=%s",
        data.get("vllm"),
        data.get("torch"),
        data.get("hip"),
        data.get("device"),
    )
    return False


def _build_runner_script(
    work_dir: str,
    model: str,
    port: int,
    health_timeout: int,
    bench_timeout: int,
    flush_timeout: int,
    stop_timeout: int,
) -> str:
    """Return a self-contained bash script that runs serve + bench + /proc maps scan."""
    profile_dir = f"{work_dir}/vllm-profile"
    cfg_json = profiler_config(profile_dir)
    q_work = shlex.quote(work_dir)
    q_prof = shlex.quote(profile_dir)
    q_model = shlex.quote(model)
    q_cfg = shlex.quote(cfg_json)
    return f"""set -u
unset LD_PRELOAD ROCP_TOOL_LIBRARIES ROCPROFILER_REGISTER_FORCE_LOAD
export PYTHONUNBUFFERED=1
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
        vllm serve {q_model} --host 127.0.0.1 --tensor-parallel-size 1 --max-model-len 512 --enforce-eager \\
            --port "$PORT" --profiler-config {q_cfg} >> "$WORK/vllm-serve.log" 2>&1 &
    else
        VLLM_TORCH_PROFILER_DIR="$PROF" vllm serve {q_model} --host 127.0.0.1 --tensor-parallel-size 1 \\
            --max-model-len 512 --enforce-eager --port "$PORT" >> "$WORK/vllm-serve.log" 2>&1 &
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
        grep -q "librocprofiler-sdk" "$f" 2>/dev/null && echo "$pid" >> "$WORK/maps_sdk.txt"
        grep -q "libroctracer" "$f" 2>/dev/null && echo "$pid" >> "$WORK/maps_roctracer.txt"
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
            echo '{{"bench_exit":null,"timed_out":true,"server_died":false}}' > "$WORK/status.json"
        else
            echo '{{"bench_exit":null,"timed_out":false,"server_died":true}}' > "$WORK/status.json"
        fi
        exit 0
    fi
fi

vllm bench serve --backend openai --base-url "http://127.0.0.1:$PORT" --model {q_model} \\
    --dataset-name random --random-input-len 32 --random-output-len 8 \\
    --num-prompts 2 --profile > "$WORK/bench.log" 2>&1 &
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
    sleep 5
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
printf '{{"bench_exit":%s,"timed_out":%s,"server_died":%s}}\\n' \\
    "$BENCH_EXIT" "$TIMED_OUT" "$SERVER_DIED" > "$WORK/status.json"
"""


def _collect_trace_summary(target_executor, profile_dir: str) -> TraceSummary:
    res = target_executor.run(
        f"python3 -c {shlex.quote(_PY_SUMMARIZE_TRACES)} {shlex.quote(profile_dir)}",
        timeout=120.0,
    )
    if not res.ok or not (res.stdout or "").strip():
        pytest.fail(f"Failed to summarize traces in {profile_dir}: {(res.stderr or res.stdout)[-500:]}")
    raw = json.loads(res.stdout.strip().splitlines()[-1])
    return TraceSummary(
        trace_names=list(raw.get("trace_names", [])),
        categories=list(raw.get("categories", [])),
        kernel_tracks=int(raw.get("kernel_tracks", 0)),
        kernel_events=int(raw.get("kernel_events", 0)),
        example_kernel=str(raw.get("example_kernel", "")),
    )


@pytest.mark.ci.nightly
@pytest.mark.ci.weekly
@pytest.mark.runtime.medium
@pytest.mark.container(image=VLLM_DOCKER_IMAGE, ipc="host", extra_run_flags=_CONTAINER_EXTRA_FLAGS)
def test_vllm_torch_profiler_rocprofiler_sdk(target_executor, vllm_model: str):
    """TP-VLLM-01: vLLM torch profiler records GPU kernels via rocprofiler-sdk on a single GPU.

    Executed inside the ROCm vLLM container managed by ``ContainerExecutor`` with
    the framework-allocated ``ROCR_VISIBLE_DEVICES`` GPU. Starts ``vllm serve``
    with the torch profiler enabled, runs ``vllm bench serve --profile``, samples
    ``/proc/[0-9]*/maps`` during the profile, and verifies positive-duration
    ``kernel`` trace events with ``librocprofiler-sdk`` mapped.
    """
    if _preflight(target_executor):
        return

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
            model=vllm_model,
            port=port,
            health_timeout=health_timeout,
            bench_timeout=bench_timeout,
            flush_timeout=flush_timeout,
            stop_timeout=stop_timeout,
        )
        run_res = target_executor.run(f"bash -c {shlex.quote(script)}", timeout=run_timeout)

        status_res = target_executor.run(f"cat {shlex.quote(work_dir)}/status.json", timeout=60.0)
        if not status_res.ok or not (status_res.stdout or "").strip():
            pytest.fail(
                f"Runner did not produce status.json (runner exit={run_res.exit_code}): "
                f"{(run_res.stderr or run_res.stdout)[-1000:]}"
            )
        status = json.loads(status_res.stdout)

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

        verdict = judge(
            bench_exit=status.get("bench_exit"),
            timed_out=bool(status.get("timed_out")),
            server_died=bool(status.get("server_died")),
            serve_log=serve_log,
            bench_log=bench_log,
            trace_summary=trace_summary,
            maps=maps,
        )
        logger.info(
            "TP-VLLM-01 verdict: passed=%s bench_exit=%s traces=%d kernel_tracks=%d kernel_events=%d sdk_pids=%s",
            verdict.passed,
            verdict.bench_exit,
            len(verdict.trace_names),
            verdict.kernel_tracks,
            verdict.kernel_events,
            verdict.sdk_pids,
        )
        assert verdict.passed, (
            "TP-VLLM-01 failed:\n"
            + "\n".join(verdict.problems)
            + f"\nkernel_tracks={verdict.kernel_tracks} kernel_events={verdict.kernel_events}"
            + f"\nsdk_pids={verdict.sdk_pids} roctracer_pids={verdict.roctracer_pids}"
            + f"\n--- vllm-serve.log (tail) ---\n{serve_log[-2000:]}"
            + f"\n--- bench.log (tail) ---\n{bench_log[-2000:]}"
        )
    finally:
        target_executor.run(f"rm -rf {shlex.quote(work_dir)}", timeout=60.0)

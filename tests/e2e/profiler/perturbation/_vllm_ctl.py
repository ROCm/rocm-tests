# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Controller-side preconditions of the vLLM serving cases: idle node, model at its revision in the Hugging Face cache
(offline only, ``_hf``; not cached: BLOCKED with the pre-fetch command), tensor-parallel size that fits, the `vllm`
executable and an optional separate rocprof-sys install.

Variables: ROCM_TEST_PROFILER_HF_HUB (a Hugging Face hub cache directory on the node, tried before the default cache),
ROCM_TEST_PROFILER_VLLM_TP (force the tensor-parallel size), ROCM_TEST_PROFILER_ROCPROF_SYS_DIR (a rocprof-sys install
with bin/ and lib/ from the same ROCm build, for PyTorch environments without one).
"""

from __future__ import annotations

import os
import posixpath
import time

from tests.common.profiler.command import join
from tests.common.profiler.verdict import BLOCKED, INFRA_ERROR, UNSUPPORTED, Verdict
from tests.e2e.profiler import _hf
from tests.e2e.profiler._context import CaseContext

CACHED = (
    "import sys; from huggingface_hub import snapshot_download as s; "
    "s(sys.argv[1], revision=sys.argv[2] or None, local_files_only=True)"
)
PICK_TP = r"""
import glob, json, os, sys
from huggingface_hub import snapshot_download
model, mx, util, forced = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[6]
ngpu, mem = int(sys.argv[4]), float(sys.argv[5])
d = snapshot_download(model, revision=sys.argv[7] or None, local_files_only=True)
cfg = json.load(open(os.path.join(d, "config.json")))
cfg = cfg.get("text_config", cfg)
heads = cfg.get("num_attention_heads", 1); kv = cfg.get("num_key_value_heads", heads)
gb = sum(os.path.getsize(f) for f in glob.glob(os.path.join(d, "*.safetensors"))) / 2**30
def ok(tp):
    return heads % tp == 0 and (kv % tp == 0 or tp % kv == 0)
if forced:
    tp = int(forced)
    if tp > ngpu:
        print(f"none needs_{tp}_gpus"); sys.exit()
else:
    tp = 1
    while tp * 2 <= min(mx, ngpu) and ok(tp * 2):
        tp *= 2
if gb * 1.3 > tp * mem * util:
    print(f"none model_{gb:.0f}GB_does_not_fit_tp{tp}"); sys.exit()
print(tp, f"model_gb={gb:.1f}")
"""


def parse_tp(line: str) -> tuple[int | None, str]:
    """(tp, info) from the TP chooser's last line; (None, why) when nothing fits, (None, '') when it printed nothing."""
    line = line.strip().splitlines()[-1] if line.strip() else ""
    if not line:
        return None, ""
    if line.startswith("none"):
        return None, line[5:] or "none"
    tp, _, info = line.partition(" ")
    return (int(tp), info) if tp.isdigit() else (None, "")


def idle_node(ctx: CaseContext, limit: float = 30.0) -> list[int]:
    end = time.monotonic() + limit
    while True:
        left = ctx.node.gpu_procs()["pids"]
        if not left or time.monotonic() >= end:
            return left
        time.sleep(2)


def vllm_setup(
    ctx: CaseContext, model: str, ngpu: int, *, mx: int, util: float, min_gpus: int = 1, revision: str = ""
) -> dict | Verdict:
    """The serving spec (python, vllm, model, hub, tp, path_prepend, serve_args) or the verdict that stops the case;
    *revision* ('' = as cached) pins the model."""
    left = idle_node(ctx)
    if left:
        return Verdict(INFRA_ERROR, reason=f"other GPU processes running (pids {left})")
    if ngpu < min_gpus:
        return Verdict(UNSUPPORTED, reason=f"hardware tier too small: needs {min_gpus} GPUs (gpus={ngpu})")
    py = ctx.torch_python
    hub = os.environ.get("ROCM_TEST_PROFILER_HF_HUB", "")
    found = None
    for h in ([hub] if hub else []) + [""]:
        env = {"HF_HUB_OFFLINE": "1", **({"HF_HUB_CACHE": h} if h else {})}
        if (
            ctx.run([py, "-c", CACHED, model, revision], cwd=ctx.work, timeout=300, env=env, label="model_cached").rc
            == 0
        ):
            found = h
            break
    if found is None:
        return Verdict(BLOCKED, reason=_hf.blocked_reason([(model, revision)]).removeprefix("BLOCKED: "))
    env = {"HF_HUB_OFFLINE": "1", **({"HF_HUB_CACHE": found} if found else {})}
    mem = ctx.hw().get("mem_gb") or 0
    forced = os.environ.get("ROCM_TEST_PROFILER_VLLM_TP", "")
    rr = ctx.run(
        [py, "-c", PICK_TP, model, str(mx), str(util), str(ngpu), str(mem), forced, revision],
        cwd=ctx.work,
        timeout=300,
        env=env,
        label="pick_tp",
    )
    tp, info = parse_tp(rr.output)
    if tp is None:
        if info:
            return Verdict(UNSUPPORTED, reason=f"hardware tier too small: {info}")
        return Verdict(INFRA_ERROR, reason=f"model config not readable: {model}")
    exe = posixpath.join(posixpath.dirname(py), "vllm")
    vllm = [exe] if ctx.sh(f"test -x {join([exe])}").ok else ["vllm"]
    sysdir = os.environ.get("ROCM_TEST_PROFILER_ROCPROF_SYS_DIR") or ctx.node.rock_dir
    return {
        "python": py,
        "vllm": vllm,
        "model": model,
        "hub": found,
        "tp": tp,
        "tp_info": info,
        "path_prepend": posixpath.join(sysdir, "bin"),
        "serve_args": _hf.serve_args(revision),
    }

#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""JAX-PROF-01: jax.profiler trace of a 4-7B parameter LLM inference on one ROCm GPU.

The script covers the Ubuntu run after the container (or a ROCm host shell)
is already open:

  1. Resolve ROCm and bind one GPU with ROCR_VISIBLE_DEVICES only.
  2. Confirm that JAX has a ROCm device and that ROCm profiling libraries
     (rocprofiler-sdk or roctracer) are installed.
  3. Read the architecture named by ``--model``, count its parameters, and
     require 4 to 8 billion. Find the weights and the tokenizer.
  4. Write a worker program and run it. The worker builds that decoder in
     JAX, loads the real weights (GGUF or safetensors, converted to bf16),
     runs one untraced pass to compile, then runs prefill plus greedy
     decode of ``--prompt`` inside ``jax.profiler.start_trace`` and
     ``stop_trace``.
  5. Check the worker. The ROCm profiler library has to be loaded into the
     JAX process after ``start_trace``. The traced pass has to produce the
     same token ids as the untraced pass.
  6. Check the trace files. ``*.xplane.pb`` and ``*.trace.json.gz`` must be
     non-empty. The trace must hold a ``/device:GPU`` process with more than
     0 GPU kernel dispatches (``X`` events with ``dur`` > 0 that carry
     ``kernel_details``). Every dispatch needs a name and a valid timestamp,
     and there must be at least one dispatch per prefill and decode step.
     The script prints a dispatch summary: totals, per device and stream
     busy time, dispatches in the prefill and decode spans (and per decode
     step), launch geometry, kernel categories, and the top kernels by GPU
     time. The same summary goes to ``jax_kernel_summary.json`` in
     ``--work-dir``. WARN lines flag findings that do not break the
     criteria: GPU and host clocks not aligned, decode steps without
     kernels or with uneven kernel counts, no GEMM kernel, launch sizes the
     hardware cannot run, more than one GPU, a perfetto trace without GPU
     events. ``--strict-trace`` turns every WARN into a failure.
  7. Record ROCm path, JAX version, GPU, gfx name, command, exit code, and
     the artifacts.

``--model`` accepts a GGUF file, a
local Hugging Face directory, a Hugging Face id, or a preset name.

  * A GGUF such as Qwen2.5-7B-Instruct-Q4_K_M.gguf. The header gives the
    architecture and the tensor table. The tensors are dequantized on the
    host (numpy) to bf16 and loaded into the JAX parameters. Supported
    tensor types: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K,
    and Q6_K. That covers Q4_K_M, Q5_K_M, and Q8_0 files. llama-architecture
    files store q and k with a permuted RoPE layout; the loader undoes it.
  * A directory with ``config.json`` and ``*.safetensors`` (single file or
    sharded with ``model.safetensors.index.json``).
  * A Hugging Face id. ``config.json`` is read, and the safetensors files
    and tokenizer files are downloaded with huggingface_hub into the usual
    Hugging Face cache.
  * A preset: ``qwen25_7b_q4km`` and ``qwen2.5-7b`` (7.6B), ``mistral-7b``
    (7.2B), ``llama2-7b`` (6.7B). A preset has no weights, so it runs with
    random weights.

``--weights auto`` (default) uses real weights for a GGUF, a directory with
safetensors, and a Hugging Face id, and random weights for a preset or a
directory without safetensors (the script prints which). ``--weights real``
fails when real weights are unavailable. ``--weights random`` keeps only the
architecture. Real weights need numpy on the host.

XLA has no Q4_K_M kernels. A Q4_K_M GGUF is therefore dequantized to bf16
when it is loaded, and the GPU runs bf16 GEMM, GEMV, attention, and
normalization kernels. The profile does not contain quantized kernels.

The prompt is ``--prompt``. It is tokenized with the Hugging Face tokenizer
of the model directory or id, or with the tokenizer inside the GGUF
(``transformers`` reads it), or with ``--tokenizer``. The generated text is
printed. Without a tokenizer the run uses synthetic token ids and the output
is not text; the script prints a warning. Random weights always use
synthetic ids.

Supported families are llama, mistral, and qwen2 (Qwen2 adds q, k, and v
biases). RoPE scaling is ignored, so a model that depends on it (Llama 3.1
beyond its base context) gives slightly different text.

JAX selects the profiling backend inside its GPU plugin. On ROCm, XLA's
device tracer calls roctracer and rocprofiler-sdk. This script requires one
of ``librocprofiler-sdk.so``, ``libroctracer64.so``, or
``librocprofiler64.so`` in ``/proc/self/maps`` of the JAX process. A trace
without one of them did not come from a ROCm profiling tool.

Do not run rocprofv3, Proton, or another rocprofiler client around this
script. Two clients in one process are not a supported pairing.

``--clean`` deletes what this script wrote in ``--work-dir`` and exits:
the ``jax_trace`` directory, ``jax_infer_worker.py``, ``jax_infer_spec.json``,
and ``jax_kernel_summary.json``. Anything else in that directory is kept.
It needs no GPU and no ``--model``.

Exit codes:
  0 pass
  1 case failed (JAX device, worker, token ids, backend, or trace check)
  2 prerequisite failed (ROCm, JAX, model or weight files, tokenizer, or parameter range)
  130 interrupted

``--self-test`` checks the trace, backend, GGUF, safetensors, dequantization,
weight-loading, and parameter-count verdicts on synthetic files and does not
need a GPU. The weight checks need numpy and are skipped without it.
"""

from __future__ import annotations

import argparse
import bisect
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import gzip
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

EXIT_PASS = 0
EXIT_FAIL = 1
EXIT_PREREQ = 2
EXIT_TIMEOUT = 124  # run_streaming killed the worker
EXIT_INTERRUPT = 130

CASE = "JAX-PROF-01"
ANNOT_PREFILL = "jax_infer_prefill"
ANNOT_DECODE = "jax_infer_decode"
KERNEL_KEY = "kernel_details"
GPU_PROCESS = "/device:GPU"

# Product families rocminfo reports for Instinct. The case records the gfx
# name either way; this map is only the label printed in the record.
INSTINCT_GFX = {
    "gfx908": "MI100",
    "gfx90a": "MI200/MI210/MI250",
    "gfx942": "MI300/MI325",
    "gfx950": "MI350",
}


# --------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------


class CheckError(Exception):
    """A pass-criteria check failed. The message starts with ``FAIL``."""


class PrerequisiteError(Exception):
    """A tool, library, or input required before the profile is missing."""


# --------------------------------------------------------------------------
# Model description
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    """Decoder-only transformer shape. ``family`` is llama or qwen2."""

    name: str
    source: str
    family: str
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    ffn: int
    vocab: int
    rope_theta: float
    rms_eps: float
    qkv_bias: bool
    tie_embeddings: bool
    quant: str = ""

    def validate(self) -> None:
        for field in ("layers", "hidden", "heads", "kv_heads", "head_dim", "ffn", "vocab"):
            if int(getattr(self, field)) < 1:
                raise PrerequisiteError(f"{self.name}: {field} must be >= 1")
        if self.heads % self.kv_heads:
            raise PrerequisiteError(f"{self.name}: heads {self.heads} is not a multiple of kv_heads {self.kv_heads}")
        if self.head_dim % 2:
            raise PrerequisiteError(f"{self.name}: head_dim {self.head_dim} is odd (RoPE needs even)")
        if self.vocab < 1000:
            raise PrerequisiteError(f"{self.name}: vocab {self.vocab} is below the 1000 the prompt uses")

    def param_count(self) -> int:
        q_out = self.heads * self.head_dim
        kv_out = self.kv_heads * self.head_dim
        per_layer = (
            self.hidden * q_out
            + 2 * self.hidden * kv_out
            + q_out * self.hidden
            + 3 * self.hidden * self.ffn
            + 2 * self.hidden
        )
        if self.qkv_bias:
            per_layer += q_out + 2 * kv_out
        total = self.layers * per_layer + self.vocab * self.hidden + self.hidden
        if not self.tie_embeddings:
            total += self.vocab * self.hidden
        return total


# HF-style fields. Values are the published configs of each model.
PRESETS: dict[str, dict[str, Any]] = {
    "qwen2.5-7b": dict(
        family="qwen2",
        layers=28,
        hidden=3584,
        heads=28,
        kv_heads=4,
        head_dim=128,
        ffn=18944,
        vocab=152064,
        rope_theta=1_000_000.0,
        rms_eps=1e-6,
        qkv_bias=True,
        tie_embeddings=False,
    ),
    "mistral-7b": dict(
        family="llama",
        layers=32,
        hidden=4096,
        heads=32,
        kv_heads=8,
        head_dim=128,
        ffn=14336,
        vocab=32000,
        rope_theta=10_000.0,
        rms_eps=1e-5,
        qkv_bias=False,
        tie_embeddings=False,
    ),
    "llama2-7b": dict(
        family="llama",
        layers=32,
        hidden=4096,
        heads=32,
        kv_heads=32,
        head_dim=128,
        ffn=11008,
        vocab=32000,
        rope_theta=10_000.0,
        rms_eps=1e-5,
        qkv_bias=False,
        tie_embeddings=False,
    ),
}
# Names that select a preset. The value is the preset key and a quant label.
PRESET_ALIASES: dict[str, tuple[str, str]] = {
    "qwen25_7b_q4km": ("qwen2.5-7b", "Q4_K_M"),
    "qwen2.5-7b": ("qwen2.5-7b", ""),
    "qwen25_7b": ("qwen2.5-7b", ""),
    "mistral-7b": ("mistral-7b", ""),
    "llama2-7b": ("llama2-7b", ""),
}

HF_FAMILIES = {"llama": "llama", "mistral": "llama", "qwen2": "qwen2"}
GGUF_ARCHES = {"llama": "llama", "qwen2": "qwen2"}

GGUF_FILE_TYPES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
}

# struct format and size by GGUF scalar type id.
GGUF_SCALARS = {
    0: ("<B", 1),
    1: ("<b", 1),
    2: ("<H", 2),
    3: ("<h", 2),
    4: ("<I", 4),
    5: ("<i", 4),
    6: ("<f", 4),
    7: ("<?", 1),
    10: ("<Q", 8),
    11: ("<q", 8),
    12: ("<d", 8),
}
GGUF_STRING = 8
GGUF_ARRAY = 9
GGUF_ARRAY_KEEP = 64


@dataclass(frozen=True)
class BigArray:
    """A GGUF array too large to keep. Only its length is used."""

    count: int


def _unpack(handle, fmt: str, size: int):
    data = handle.read(size)
    if len(data) != size:
        raise ValueError("truncated gguf file")
    return struct.unpack(fmt, data)[0]


def _gguf_string(handle) -> str:
    length = _unpack(handle, "<Q", 8)
    data = handle.read(length)
    if len(data) != length:
        raise ValueError("truncated gguf string")
    return data.decode("utf-8", "replace")


def _gguf_value(handle, vtype: int, keep: bool = False):
    if vtype in GGUF_SCALARS:
        fmt, size = GGUF_SCALARS[vtype]
        return _unpack(handle, fmt, size)
    if vtype == GGUF_STRING:
        return _gguf_string(handle)
    if vtype == GGUF_ARRAY:
        etype = _unpack(handle, "<I", 4)
        count = _unpack(handle, "<Q", 8)
        if etype in GGUF_SCALARS:
            fmt, size = GGUF_SCALARS[etype]
            if keep or count <= GGUF_ARRAY_KEEP:
                return [_unpack(handle, fmt, size) for _ in range(count)]
            handle.seek(count * size, os.SEEK_CUR)
            return BigArray(count)
        if etype == GGUF_STRING:
            if keep:
                return [_gguf_string(handle) for _ in range(count)]
            for _ in range(count):
                length = _unpack(handle, "<Q", 8)
                handle.seek(length, os.SEEK_CUR)
            return BigArray(count)
        raise ValueError(f"unsupported gguf array element type {etype}")
    raise ValueError(f"unknown gguf value type {vtype}")


# GGML tensor types this script can dequantize: id -> (name, values per block, bytes per block).
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    30: ("BF16", 1, 2),
}
GGML_UNSUPPORTED = {
    10: "Q2_K",
    11: "Q3_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    29: "IQ1_M",
}


@dataclass(frozen=True)
class GgufTensor:
    """One entry of the GGUF tensor table."""

    dims: tuple[int, ...]  # GGUF order: dims[0] is the fastest-varying (input) dimension
    ggml_type: int
    offset: int  # absolute file offset of the tensor data
    nbytes: int  # -1 when the type is not supported

    @property
    def type_name(self) -> str:
        if self.ggml_type in GGML_TYPES:
            return GGML_TYPES[self.ggml_type][0]
        return GGML_UNSUPPORTED.get(self.ggml_type, f"type{self.ggml_type}")


def ggml_nbytes(dims: Sequence[int], ggml_type: int) -> int:
    if ggml_type not in GGML_TYPES:
        return -1
    _, per_block, block_bytes = GGML_TYPES[ggml_type]
    count = math.prod(dims)
    if count % per_block:
        return -1
    return count // per_block * block_bytes


def read_gguf_header(path: Path, keep_prefix: str = "") -> tuple[dict[str, Any], dict[str, GgufTensor]]:
    """Return (metadata, tensor table). Tensor data is never read.

    Large arrays are reduced to their length, except under keys starting with ``keep_prefix``.
    """
    metadata: dict[str, Any] = {}
    tensors: dict[str, GgufTensor] = {}
    try:
        with path.open("rb") as handle:
            if handle.read(4) != b"GGUF":
                raise ValueError("missing GGUF magic")
            version = _unpack(handle, "<I", 4)
            if version < 2:
                raise ValueError(f"GGUF version {version} is not supported (need 2 or 3)")
            tensor_count = _unpack(handle, "<Q", 8)
            kv_count = _unpack(handle, "<Q", 8)
            for _ in range(kv_count):
                key = _gguf_string(handle)
                vtype = _unpack(handle, "<I", 4)
                metadata[key] = _gguf_value(handle, vtype, bool(keep_prefix) and key.startswith(keep_prefix))
            relative: dict[str, tuple[tuple[int, ...], int, int]] = {}
            for _ in range(tensor_count):
                name = _gguf_string(handle)
                n_dims = _unpack(handle, "<I", 4)
                dims = struct.unpack(f"<{n_dims}Q", handle.read(8 * n_dims))
                ggml_type = _unpack(handle, "<I", 4)
                offset = _unpack(handle, "<Q", 8)
                relative[name] = (tuple(dims), ggml_type, offset)
            align = int(metadata.get("general.alignment", 32)) or 32
            data_start = (handle.tell() + align - 1) // align * align
            for name, (dims, ggml_type, offset) in relative.items():
                tensors[name] = GgufTensor(dims, ggml_type, data_start + offset, ggml_nbytes(dims, ggml_type))
    except (OSError, ValueError, struct.error) as exc:
        raise PrerequisiteError(f"cannot read GGUF header of {path}: {exc}") from exc
    return metadata, tensors


def spec_from_gguf(path: Path) -> ModelSpec:
    metadata, tensors = read_gguf_header(path)
    arch = str(metadata.get("general.architecture", ""))
    if arch not in GGUF_ARCHES:
        raise PrerequisiteError(
            f"GGUF architecture {arch!r} is not supported. Supported: {', '.join(sorted(GGUF_ARCHES))}"
        )

    def number(suffix: str, default=None):
        value = metadata.get(f"{arch}.{suffix}", default)
        if value is None:
            raise PrerequisiteError(f"GGUF {path.name} has no {arch}.{suffix}")
        if isinstance(value, list):
            value = value[0]
        return value

    heads = int(number("attention.head_count"))
    hidden = int(number("embedding_length"))
    kv_heads = int(number("attention.head_count_kv", heads))
    head_dim = int(metadata.get(f"{arch}.attention.key_length") or hidden // heads)
    # The embedding matrix decides the vocabulary. The tokenizer list can be shorter
    # (Qwen2.5 pads the embedding rows), and the loader needs the row count.
    vocab = None
    if "token_embd.weight" in tensors and len(tensors["token_embd.weight"].dims) == 2:
        vocab = tensors["token_embd.weight"].dims[1]
    if vocab is None:
        vocab = metadata.get(f"{arch}.vocab_size")
    if vocab is None:
        tokens = metadata.get("tokenizer.ggml.tokens")
        if isinstance(tokens, BigArray):
            vocab = tokens.count
        elif isinstance(tokens, list):
            vocab = len(tokens)
    if vocab is None:
        raise PrerequisiteError(f"GGUF {path.name} does not give a vocabulary size")
    file_type = metadata.get("general.file_type")
    spec = ModelSpec(
        name=str(metadata.get("general.name") or path.stem),
        source=str(path),
        family=GGUF_ARCHES[arch],
        layers=int(number("block_count")),
        hidden=hidden,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        ffn=int(number("feed_forward_length")),
        vocab=int(vocab),
        rope_theta=float(number("rope.freq_base", 10000.0)),
        rms_eps=float(number("attention.layer_norm_rms_epsilon", 1e-5)),
        qkv_bias="blk.0.attn_q.bias" in tensors,
        tie_embeddings="output.weight" not in tensors,
        quant=GGUF_FILE_TYPES.get(file_type, "") if isinstance(file_type, int) else "",
    )
    spec.validate()
    return spec


def spec_from_hf_config(cfg: Mapping[str, Any], name: str, source: str) -> ModelSpec:
    model_type = str(cfg.get("model_type", ""))
    if model_type not in HF_FAMILIES:
        raise PrerequisiteError(
            f"model_type {model_type!r} is not supported. Supported: {', '.join(sorted(HF_FAMILIES))}"
        )
    for key in ("hidden_size", "num_hidden_layers", "num_attention_heads", "intermediate_size", "vocab_size"):
        if key not in cfg:
            raise PrerequisiteError(f"config.json for {name} has no {key}")
    heads = int(cfg["num_attention_heads"])
    hidden = int(cfg["hidden_size"])
    head_dim = cfg.get("head_dim")
    if not head_dim:
        if hidden % heads:
            raise PrerequisiteError(f"{name}: hidden_size {hidden} is not divisible by {heads} heads")
        head_dim = hidden // heads
    family = HF_FAMILIES[model_type]
    bias_default = family == "qwen2"
    spec = ModelSpec(
        name=name,
        source=source,
        family=family,
        layers=int(cfg["num_hidden_layers"]),
        hidden=hidden,
        heads=heads,
        kv_heads=int(cfg.get("num_key_value_heads") or heads),
        head_dim=int(head_dim),
        ffn=int(cfg["intermediate_size"]),
        vocab=int(cfg["vocab_size"]),
        rope_theta=float(cfg.get("rope_theta", 10000.0)),
        rms_eps=float(cfg.get("rms_norm_eps", 1e-5)),
        qkv_bias=bool(cfg.get("attention_bias", bias_default)),
        tie_embeddings=bool(cfg.get("tie_word_embeddings", False)),
    )
    spec.validate()
    return spec


def spec_from_preset(alias: str) -> ModelSpec:
    key, quant = PRESET_ALIASES[alias.lower()]
    spec = ModelSpec(name=alias, source=f"preset:{key}", quant=quant, **PRESETS[key])
    spec.validate()
    return spec


def fetch_hf_config(model_id: str) -> dict[str, Any]:
    """Download only config.json for a Hugging Face id."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    try:
        from huggingface_hub import hf_hub_download  # type: ignore

        path = hf_hub_download(model_id, "config.json", token=token)
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except ImportError:
        pass
    except Exception as exc:
        raise PrerequisiteError(f"could not download config.json for {model_id}: {exc}") from exc

    import urllib.error
    import urllib.request

    request = urllib.request.Request(f"https://huggingface.co/{model_id}/resolve/main/config.json")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError) as exc:
        raise PrerequisiteError(f"could not download config.json for {model_id}: {exc}") from exc


def classify_model(text: str) -> tuple[str, str]:
    """Return ``(gguf|hf_dir|hf_id|preset, location)`` for a ``--model`` value.

    Paths win over preset names. A missing path is a prerequisite error.
    Nothing is downloaded here.
    """
    raw = text.strip()
    if not raw:
        raise PrerequisiteError("model argument is empty")
    path = Path(raw).expanduser()
    looks_like_path = (
        raw.startswith(("/", ".", "~"))
        or "\\" in raw
        or path.suffix.lower() == ".gguf"
        or path.is_file()
        or path.is_dir()
    )
    if path.is_file():
        if path.stat().st_size == 0:
            raise PrerequisiteError(f"model file is empty: {path}")
        with path.open("rb") as handle:
            magic = handle.read(4)
        if path.suffix.lower() == ".gguf" or magic == b"GGUF":
            if magic != b"GGUF":
                raise PrerequisiteError(f"model file is not a GGUF: {path}")
            return "gguf", str(path.resolve())
        raise PrerequisiteError(f"model file is not a GGUF: {path}")
    if path.is_dir():
        if not (path / "config.json").is_file():
            raise PrerequisiteError(f"model directory has no config.json: {path}")
        return "hf_dir", str(path.resolve())
    if looks_like_path:
        raise PrerequisiteError(f"model path does not exist: {path}")
    if raw.lower() in PRESET_ALIASES:
        return "preset", raw.lower()
    return "hf_id", raw


def load_model_spec(text: str) -> ModelSpec:
    kind, location = classify_model(text)
    if kind == "gguf":
        return spec_from_gguf(Path(location))
    if kind == "hf_dir":
        cfg = json.loads((Path(location) / "config.json").read_text(encoding="utf-8"))
        return spec_from_hf_config(cfg, Path(location).name, location)
    if kind == "preset":
        return spec_from_preset(location)
    return spec_from_hf_config(fetch_hf_config(location), location, location)


def check_param_range(spec: ModelSpec, low_b: float, high_b: float) -> int:
    count = spec.param_count()
    billions = count / 1e9
    if not (low_b <= billions <= high_b):
        raise PrerequisiteError(
            f"{spec.name} has {billions:.2f}B parameters. This case needs {low_b:g}B to {high_b:g}B. "
            "Choose another --model, or widen --min-params-b / --max-params-b."
        )
    return count


# --------------------------------------------------------------------------
# Weights and tokenizer
# --------------------------------------------------------------------------

WEIGHT_MODES = ("auto", "real", "random")
HF_DOWNLOAD_PATTERNS = ["*.safetensors", "*.json", "*.txt", "*.model", "tokenizer*"]


def find_safetensors(directory: Path) -> list[str]:
    """Shards named by model.safetensors.index.json, else model.safetensors, else *.safetensors."""
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        except (OSError, ValueError, KeyError) as exc:
            raise PrerequisiteError(f"cannot read {index}: {exc}") from exc
        files = [directory / name for name in sorted(set(weight_map.values()))]
        missing = [str(path) for path in files if not path.is_file()]
        if missing:
            raise PrerequisiteError(f"safetensors shard missing: {', '.join(missing[:3])}")
        return [str(path) for path in files]
    single = directory / "model.safetensors"
    if single.is_file():
        return [str(single)]
    return [str(path) for path in sorted(directory.glob("*.safetensors"))]


def download_hf_snapshot(model_id: str) -> Path:
    """Download the safetensors, config, and tokenizer files of a Hugging Face id."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except ImportError as exc:
        raise PrerequisiteError(
            f"downloading the weights of {model_id} needs huggingface_hub (pip install huggingface_hub). "
            "Or download the model and pass its directory"
        ) from exc
    print(f"download {model_id} (safetensors, config, tokenizer) into the Hugging Face cache", flush=True)
    try:
        return Path(snapshot_download(model_id, allow_patterns=HF_DOWNLOAD_PATTERNS, token=token))
    except Exception as exc:
        raise PrerequisiteError(f"could not download {model_id}: {exc}") from exc


def _list_names(names: Sequence[str], limit: int = 4) -> str:
    return ", ".join(names[:limit]) + (" ..." if len(names) > limit else "")


def plan_gguf_weights(path: Path, spec: ModelSpec) -> dict[str, Any]:
    """Tensor table of a GGUF, checked for every tensor the model needs."""
    metadata, tensors = read_gguf_header(path)
    required = weights_ns()["required_tensors"](asdict(spec), "gguf")
    missing = [name for name in required if name not in tensors]
    if missing:
        raise PrerequisiteError(f"GGUF {path.name} lacks tensors this loader needs: {_list_names(missing)}")
    unsupported = sorted({tensors[name].type_name for name in required if tensors[name].nbytes < 0})
    if unsupported:
        supported = ", ".join(entry[0] for entry in GGML_TYPES.values())
        raise PrerequisiteError(
            f"GGUF {path.name} uses tensor types this script cannot dequantize: {', '.join(unsupported)}. "
            f"Supported: {supported}"
        )
    size = path.stat().st_size
    cut = [name for name in required if tensors[name].offset + tensors[name].nbytes > size]
    if cut:
        raise PrerequisiteError(f"GGUF {path.name} is truncated ({_list_names(cut)} run past the end of the file)")
    histogram = Counter(tensors[name].type_name for name in required)
    print("gguf_tensor_types=" + ", ".join(f"{k}:{v}" for k, v in sorted(histogram.items())), flush=True)
    return {
        "kind": "gguf",
        "path": str(path),
        "arch": str(metadata.get("general.architecture", "")),
        "quant": spec.quant,
        "tensors": {
            name: {
                "dims": list(tensors[name].dims),
                "type": tensors[name].ggml_type,
                "offset": tensors[name].offset,
                "nbytes": tensors[name].nbytes,
            }
            for name in required
        },
    }


BPE_PRE_TOKENIZERS = ("gpt2", "qwen2", "llama-bpe")


def gguf_tokenizer_plan(path: Path) -> dict[str, Any]:
    """Tokenizer of a GGUF. Byte-level BPE vocabularies are copied out so the worker needs no torch."""
    plan: dict[str, Any] = {"kind": "gguf", "path": str(path.parent), "gguf_file": path.name}
    metadata, _ = read_gguf_header(path, keep_prefix="tokenizer.ggml.")
    tokens, merges = metadata.get("tokenizer.ggml.tokens"), metadata.get("tokenizer.ggml.merges")
    pre = str(metadata.get("tokenizer.ggml.pre", "gpt2" if metadata.get("tokenizer.ggml.model") == "gpt2" else ""))
    if (
        metadata.get("tokenizer.ggml.model") == "gpt2"
        and pre in BPE_PRE_TOKENIZERS
        and isinstance(tokens, list)
        and isinstance(merges, list)
    ):
        bos = metadata.get("tokenizer.ggml.bos_token_id")
        types = metadata.get("tokenizer.ggml.token_type")
        plan["bpe"] = {
            "pre": pre,
            "tokens": tokens,
            "merges": merges,
            "types": types if isinstance(types, list) else [],
            "bos": bos if isinstance(bos, int) else None,
            "add_bos": bool(metadata.get("tokenizer.ggml.add_bos_token", False)),
        }
    return plan


def plan_safetensors_weights(files: Sequence[str], spec: ModelSpec) -> dict[str, Any]:
    namespace = weights_ns()
    entries: dict[str, Any] = {}
    try:
        for path in files:
            entries.update(namespace["safetensors_header"](path)[1])
    except (OSError, ValueError, KeyError) as exc:
        raise PrerequisiteError(f"cannot read a safetensors header: {exc}") from exc
    required = namespace["required_tensors"](asdict(spec), "hf")
    missing = [name for name in required if name not in entries]
    if missing:
        raise PrerequisiteError(f"safetensors files lack tensors this loader needs: {_list_names(missing)}")
    bad = sorted({entries[name]["dtype"] for name in required} - set(namespace["ST_ITEMSIZE"]))
    if bad:
        raise PrerequisiteError(f"safetensors dtypes not supported: {', '.join(bad)} (need F32, F16, or BF16)")
    return {"kind": "safetensors", "files": list(files)}


def plan_weights(
    mode: str, kind: str, location: str, spec: ModelSpec, tokenizer_arg: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Choose the weights and the tokenizer for a model. Returns (weights, tokenizer) for the worker."""
    if mode not in WEIGHT_MODES:
        raise PrerequisiteError(f"--weights must be one of {', '.join(WEIGHT_MODES)}")
    none = {"kind": "none"}
    random_weights = {"kind": "random"}
    explicit: dict[str, Any] | None = None
    if tokenizer_arg:
        local = Path(tokenizer_arg).expanduser()
        explicit = {"kind": "hf", "path": str(local.resolve()) if local.is_dir() else tokenizer_arg, "required": True}

    if mode == "random":
        return random_weights, none
    if kind == "preset":
        if mode == "real":
            raise PrerequisiteError(
                f"--weights real needs a model with weights. {location} is a preset with none. "
                "Use a GGUF file, a model directory, or a Hugging Face id"
            )
        print("weights: preset has no weights; using random weights", flush=True)
        return random_weights, none

    if kind == "gguf":
        path = Path(location)
        weights = plan_gguf_weights(path, spec)
        return weights, explicit or gguf_tokenizer_plan(path)

    if kind == "hf_id":
        location = str(download_hf_snapshot(location))
    directory = Path(location)
    files = find_safetensors(directory)
    if not files:
        if mode == "real":
            raise PrerequisiteError(f"--weights real: no *.safetensors files in {directory}")
        print(f"weights: no *.safetensors in {directory}; using random weights", flush=True)
        return random_weights, none
    weights = plan_safetensors_weights(files, spec)
    return weights, explicit or {"kind": "hf", "path": str(directory)}


def check_generated_text(output: str) -> list[str]:
    """With a tokenizer, the generated text must be non-empty. Without one, only warn."""
    tokenizer = worker_line(output, "tokenizer") or "none"
    weights = (worker_line(output, "weights") or "").split(" ")[0]
    if tokenizer == "none" or tokenizer.startswith("failed"):
        if weights and weights != "random":
            note = tokenizer if tokenizer.startswith("failed") else "no tokenizer"
            return [f"WARN real weights ran with synthetic prompt ids ({note}); the output is token ids, not text"]
        return []
    raw = worker_line(output, "generated_text")
    if raw is None:
        raise CheckError("FAIL generated_text line missing")
    try:
        text = json.loads(raw)
    except ValueError as exc:
        raise CheckError(f"FAIL generated_text is not JSON: {exc}") from exc
    if not str(text).strip():
        raise CheckError("FAIL generated text is empty")
    return [f"generated_text={text!r}"]


# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------


def shutil_which(name: str, env: Mapping[str, str]) -> str | None:
    for directory in env.get("PATH", "").split(os.pathsep):
        if not directory:
            continue
        candidate = Path(directory) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def build_env(rocm: Path, device: str) -> dict[str, str]:
    """One ROCm device, no HIP/CUDA masks, no preloaded profiler, no forced platform."""
    env = dict(os.environ)
    for name in (
        "LD_PRELOAD",
        "HIP_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "JAX_ROCM_VISIBLE_DEVICES",
        "JAX_PLATFORMS",
        "JAX_PLATFORM_NAME",
    ):
        env.pop(name, None)
    env["ROCR_VISIBLE_DEVICES"] = device
    env["ROCM_PATH"] = str(rocm)
    env["PATH"] = os.pathsep.join(filter(None, [str(rocm / "bin"), env.get("PATH", "")]))
    libs = [str(rocm / "lib")]
    for entry in env.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if entry and entry not in libs:
            libs.append(entry)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(libs)
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")
    return env


WHEEL_ROCM_PROBE = """\
import os
try:
    import _rocm_sdk_core
except Exception:
    raise SystemExit(0)
print(os.path.dirname(_rocm_sdk_core.__file__))
"""


def run_python(script: str, env: Mapping[str, str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", script],
        env=dict(env),
        capture_output=True,
        text=True,
    )


def resolve_rocm(requested: str | None, env: Mapping[str, str]) -> Path:
    """Order: --rocm-path, ROCM_PATH, /opt/rocm, the pip _rocm_sdk_core directory."""
    if requested:
        path = Path(requested).expanduser().resolve()
        if not path.is_dir():
            raise PrerequisiteError(f"--rocm-path does not exist: {path}")
        return path
    for text in (env.get("ROCM_PATH", ""), "/opt/rocm"):
        if text and Path(text).is_dir():
            return Path(text).expanduser().resolve()
    proc = run_python(WHEEL_ROCM_PROBE, env)
    wheel = proc.stdout.strip().splitlines()[-1].strip() if proc.stdout.strip() else ""
    if wheel and Path(wheel).is_dir():
        return Path(wheel).resolve()
    raise PrerequisiteError(
        "no ROCm prefix found. Neither ROCM_PATH nor /opt/rocm exists, and "
        "_rocm_sdk_core is not installed. Pass --rocm-path."
    )


def detect_gfx(env: Mapping[str, str]) -> str:
    rocminfo = shutil_which("rocminfo", env)
    if rocminfo is None:
        raise PrerequisiteError(f"rocminfo not on PATH ({env.get('ROCM_PATH', '')}/bin)")
    proc = subprocess.run([rocminfo], env=dict(env), capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        raise PrerequisiteError(f"rocminfo exited {proc.returncode}: {detail[-1] if detail else ''}")
    match = re.search(r"Name:\s*(gfx[0-9a-f]+)", proc.stdout)
    if not match:
        raise PrerequisiteError("rocminfo did not report a gfx name")
    return match.group(1)


PROFILER_LIB_GLOBS = ("librocprofiler-sdk.so*", "libroctracer64.so*", "librocprofiler64.so*")


def find_profiler_libs(rocm: Path) -> list[Path]:
    """ROCm profiling libraries installed under the ROCm prefix."""
    found: list[Path] = []
    for directory in (rocm / "lib", rocm / "lib64"):
        if not directory.is_dir():
            continue
        for pattern in PROFILER_LIB_GLOBS:
            for path in sorted(directory.glob(pattern)):
                if path.is_file() and path not in found:
                    found.append(path)
    return found


JAX_PROBE = r"""
import sys
try:
    import jax
    import jax.profiler
    import jaxlib
except Exception as exc:
    print("IMPORT_ERROR jax: " + str(exc))
    sys.exit(2)
print("jax=" + jax.__version__)
print("jaxlib=" + jaxlib.__version__)
try:
    from importlib import metadata
    plugins = sorted(
        d.metadata["Name"] + "==" + d.version
        for d in metadata.distributions()
        if d.metadata["Name"] and d.metadata["Name"].lower().replace("_", "-").startswith("jax-rocm")
    )
except Exception:
    plugins = []
print("plugins=" + ",".join(plugins))
try:
    devices = jax.devices()
except Exception as exc:
    print("DEVICE_ERROR " + str(exc).splitlines()[0] if str(exc) else "DEVICE_ERROR")
    sys.exit(1)
first = devices[0] if devices else None
version = str(getattr(getattr(first, "client", None), "platform_version", "")).lower()
platform = str(getattr(first, "platform", ""))
print("platform=" + platform)
print("device=" + (str(getattr(first, "device_kind", "")) if first else ""))
print("count=" + str(len(devices)))
rocm = platform.lower() == "rocm" or "rocm" in version or "hip" in version
print("rocm=" + ("yes" if rocm else "no"))
sys.exit(0 if rocm else 1)
"""


def probe_jax(env: Mapping[str, str]) -> dict[str, str]:
    proc = run_python(JAX_PROBE, env)
    text = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode == 2 or "IMPORT_ERROR" in text:
        raise PrerequisiteError(text.strip().splitlines()[-1] if text.strip() else "jax import failed")
    for line in proc.stdout.splitlines():
        print(line, flush=True)
    values = dict(re.findall(r"(?m)^(jax|jaxlib|plugins|platform|device|count|rocm)=(.*)$", proc.stdout))
    if proc.returncode != 0 or values.get("rocm") != "yes":
        tail = text.strip().splitlines()
        detail = tail[-1] if tail else f"exit {proc.returncode}"
        raise CheckError(f"FAIL JAX does not have a ROCm device ({detail}). Install a jax-rocm plugin")
    if values.get("count") != "1":
        raise CheckError(f"FAIL JAX sees {values.get('count')} devices; expected 1 with ROCR_VISIBLE_DEVICES")
    return values


# --------------------------------------------------------------------------
# Worker program
# --------------------------------------------------------------------------

# Shared by the worker and the self-test, so the tested code is the shipped code.
MAPS_HELPER_SRC = r'''
import os
import re

_ROCM_PROFILER_LIB = re.compile(r"^(librocprofiler-sdk|libroctracer64|librocprofiler64)\.so(\.|$)")


def rocm_profiler_libs(maps_text):
    """ROCm profiling libraries mapped into a process (text of /proc/PID/maps)."""
    found = []
    for line in maps_text.splitlines():
        parts = line.split(None, 5)
        if len(parts) < 6:
            continue
        path = parts[5].strip()
        if path.endswith(" (deleted)"):
            path = path[: -len(" (deleted)")]
        if _ROCM_PROFILER_LIB.match(os.path.basename(path)) and path not in found:
            found.append(path)
    return found
'''

# Real-weight loading. numpy only, so the self-test runs it without JAX. The worker
# calls it with jax.numpy as ``xp``; the self-test calls it with numpy.
WEIGHTS_BODY = r'''
import json
import struct

import numpy as np


def _f16_col(blocks, lo):
    """float16 stored at bytes lo:lo+2 of every block, as float32 of shape (n, 1)."""
    return np.ascontiguousarray(blocks[:, lo:lo + 2]).view("<f2").astype(np.float32)


def _scale_min_k4(scales):
    """The eight 6-bit scales and mins packed into 12 bytes (Q4_K and Q5_K)."""
    sc = np.empty((scales.shape[0], 8), dtype=np.float32)
    mn = np.empty((scales.shape[0], 8), dtype=np.float32)
    sc[:, :4] = scales[:, 0:4] & 63
    mn[:, :4] = scales[:, 4:8] & 63
    sc[:, 4:] = (scales[:, 8:12] & 0xF) | ((scales[:, 0:4] >> 6) << 4)
    mn[:, 4:] = (scales[:, 8:12] >> 4) | ((scales[:, 4:8] >> 6) << 4)
    return sc, mn


def _deq_q4_k(b):
    d = _f16_col(b, 0)
    dmin = _f16_col(b, 2)
    sc, mn = _scale_min_k4(b[:, 4:16])
    qs = b[:, 16:144].reshape(-1, 4, 32)
    out = np.empty((b.shape[0], 4, 2, 32), dtype=np.float32)
    for c in range(4):
        q = qs[:, c, :]
        out[:, c, 0, :] = (d * sc[:, 2 * c:2 * c + 1]) * (q & 0xF) - dmin * mn[:, 2 * c:2 * c + 1]
        out[:, c, 1, :] = (d * sc[:, 2 * c + 1:2 * c + 2]) * (q >> 4) - dmin * mn[:, 2 * c + 1:2 * c + 2]
    return out.reshape(-1, 256)


def _deq_q5_k(b):
    d = _f16_col(b, 0)
    dmin = _f16_col(b, 2)
    sc, mn = _scale_min_k4(b[:, 4:16])
    qh = b[:, 16:48]
    qs = b[:, 48:176].reshape(-1, 4, 32)
    out = np.empty((b.shape[0], 4, 2, 32), dtype=np.float32)
    for c in range(4):
        q = qs[:, c, :]
        lo = (q & 0xF) | (((qh >> (2 * c)) & 1) << 4)
        hi = (q >> 4) | (((qh >> (2 * c + 1)) & 1) << 4)
        out[:, c, 0, :] = (d * sc[:, 2 * c:2 * c + 1]) * lo - dmin * mn[:, 2 * c:2 * c + 1]
        out[:, c, 1, :] = (d * sc[:, 2 * c + 1:2 * c + 2]) * hi - dmin * mn[:, 2 * c + 1:2 * c + 2]
    return out.reshape(-1, 256)


def _deq_q6_k(b):
    ql = b[:, 0:128].reshape(-1, 2, 64)
    qh = b[:, 128:192].reshape(-1, 2, 32)
    sc = np.ascontiguousarray(b[:, 192:208]).view(np.int8).astype(np.float32).reshape(-1, 2, 8)
    d = _f16_col(b, 208)
    out = np.empty((b.shape[0], 2, 4, 32), dtype=np.float32)
    for h in range(2):
        a = ql[:, h, 0:32]
        c = ql[:, h, 32:64]
        hb = qh[:, h, :]
        quants = (
            (a & 0xF) | (((hb >> 0) & 3) << 4),
            (c & 0xF) | (((hb >> 2) & 3) << 4),
            (a >> 4) | (((hb >> 4) & 3) << 4),
            (c >> 4) | (((hb >> 6) & 3) << 4),
        )
        for s in range(4):
            scale = np.repeat(sc[:, h, 2 * s:2 * s + 2], 16, axis=1)
            out[:, h, s, :] = d * scale * (quants[s].astype(np.float32) - 32.0)
    return out.reshape(-1, 256)


def _deq_q8_0(b):
    return _f16_col(b, 0) * np.ascontiguousarray(b[:, 2:34]).view(np.int8).astype(np.float32)


def _deq_q4_0(b):
    d = _f16_col(b, 0)
    qs = b[:, 2:18]
    q = np.concatenate([qs & 0xF, qs >> 4], axis=1).astype(np.float32)
    return (q - 8.0) * d


def _deq_q4_1(b):
    d = _f16_col(b, 0)
    m = _f16_col(b, 2)
    qs = b[:, 4:20]
    return np.concatenate([qs & 0xF, qs >> 4], axis=1).astype(np.float32) * d + m


def _q5_bits(qh, qs):
    j = np.arange(16, dtype=np.uint32)
    lo = (qs & 0xF).astype(np.uint32) | (((qh >> j) & 1) << 4)
    hi = (qs >> 4).astype(np.uint32) | (((qh >> (j + 16)) & 1) << 4)
    return np.concatenate([lo, hi], axis=1).astype(np.float32)


def _deq_q5_0(b):
    d = _f16_col(b, 0)
    qh = np.ascontiguousarray(b[:, 2:6]).view("<u4")
    return (_q5_bits(qh, b[:, 6:22]) - 16.0) * d


def _deq_q5_1(b):
    d = _f16_col(b, 0)
    m = _f16_col(b, 2)
    qh = np.ascontiguousarray(b[:, 4:8]).view("<u4")
    return _q5_bits(qh, b[:, 8:24]) * d + m


_BLOCK_FUNCS = {
    2: _deq_q4_0, 3: _deq_q4_1, 6: _deq_q5_0, 7: _deq_q5_1, 8: _deq_q8_0,
    12: _deq_q4_k, 13: _deq_q5_k, 14: _deq_q6_k,
}


def raw_to_f32(raw, kind):
    """F32, F16, or BF16 bytes to float32."""
    data = np.array(raw, dtype=np.uint8, copy=True)
    if kind == "F32":
        return data.view("<f4").astype(np.float32)
    if kind == "F16":
        return data.view("<f2").astype(np.float32)
    if kind == "BF16":
        return (data.view("<u2").astype(np.uint32) << 16).view(np.float32)
    raise ValueError("unsupported dtype " + str(kind))


def dequantize(raw, qtype, nelems):
    """GGML tensor bytes to a flat float32 array of nelems values."""
    if qtype not in GGML:
        raise ValueError("unsupported GGML type %s" % qtype)
    name, per_block, block_bytes = GGML[qtype]
    if name in ("F32", "F16", "BF16"):
        out = raw_to_f32(raw, name)
    else:
        blocks = np.array(raw, dtype=np.uint8, copy=True).reshape(-1, block_bytes)
        out = _BLOCK_FUNCS[qtype](blocks).reshape(-1)
    if out.size != nelems:
        raise ValueError("%s: decoded %d values, expected %d" % (name, out.size, nelems))
    return out


def _row_elems(shape):
    return int(np.prod(shape[1:], dtype=np.int64)) if len(shape) > 1 else 1


class GgufSource:
    """Tensors of a GGUF file, read lazily by row. ``tensors`` maps name to dims/type/offset/nbytes."""

    def __init__(self, path, tensors):
        self.tensors = tensors
        self.map = np.memmap(path, dtype=np.uint8, mode="r")

    def has(self, name):
        return name in self.tensors

    def shape(self, name):
        return tuple(reversed(self.tensors[name]["dims"]))

    def rows(self, name, lo, hi):
        info = self.tensors[name]
        shape = self.shape(name)
        per_block, block_bytes = GGML[info["type"]][1:]
        row = _row_elems(shape)
        if row % per_block:
            raise ValueError("%s: row of %d values is not a whole number of blocks" % (name, row))
        row_bytes = row // per_block * block_bytes
        begin = info["offset"] + lo * row_bytes
        out = dequantize(self.map[begin:info["offset"] + hi * row_bytes], info["type"], (hi - lo) * row)
        return out.reshape((hi - lo,) + tuple(shape[1:]))


ST_ITEMSIZE = {"F32": 4, "F16": 2, "BF16": 2}


def safetensors_header(path):
    """(data offset, {tensor name: header entry}) of one .safetensors file."""
    with open(path, "rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(size).decode("utf-8"))
    header.pop("__metadata__", None)
    return 8 + size, header


class SafetensorsSource:
    """Tensors of one or more .safetensors shards, read lazily by row."""

    def __init__(self, files):
        self.entries = {}
        self.maps = {}
        for path in files:
            base, header = safetensors_header(path)
            for name, entry in header.items():
                self.entries[name] = (path, base, entry["dtype"], tuple(entry["shape"]), entry["data_offsets"])

    def has(self, name):
        return name in self.entries

    def shape(self, name):
        return self.entries[name][3]

    def rows(self, name, lo, hi):
        path, base, dtype, shape, (begin, _end) = self.entries[name]
        if dtype not in ST_ITEMSIZE:
            raise ValueError("%s: unsupported safetensors dtype %s" % (name, dtype))
        if path not in self.maps:
            self.maps[path] = np.memmap(path, dtype=np.uint8, mode="r")
        row_bytes = _row_elems(shape) * ST_ITEMSIZE[dtype]
        start = base + begin + lo * row_bytes
        out = raw_to_f32(self.maps[path][start:base + begin + hi * row_bytes], dtype)
        return out.reshape((hi - lo,) + tuple(shape[1:]))


GGUF_TOP = {"embed": "token_embd.weight", "rms_f": "output_norm.weight", "lm_head": "output.weight"}
GGUF_LAYER = {
    "rms1": "blk.{i}.attn_norm.weight", "wq": "blk.{i}.attn_q.weight", "wk": "blk.{i}.attn_k.weight",
    "wv": "blk.{i}.attn_v.weight", "wo": "blk.{i}.attn_output.weight", "rms2": "blk.{i}.ffn_norm.weight",
    "w_gate": "blk.{i}.ffn_gate.weight", "w_up": "blk.{i}.ffn_up.weight", "w_down": "blk.{i}.ffn_down.weight",
    "bq": "blk.{i}.attn_q.bias", "bk": "blk.{i}.attn_k.bias", "bv": "blk.{i}.attn_v.bias",
}
HF_TOP = {"embed": "model.embed_tokens.weight", "rms_f": "model.norm.weight", "lm_head": "lm_head.weight"}
HF_LAYER = {
    "rms1": "model.layers.{i}.input_layernorm.weight", "wq": "model.layers.{i}.self_attn.q_proj.weight",
    "wk": "model.layers.{i}.self_attn.k_proj.weight", "wv": "model.layers.{i}.self_attn.v_proj.weight",
    "wo": "model.layers.{i}.self_attn.o_proj.weight", "rms2": "model.layers.{i}.post_attention_layernorm.weight",
    "w_gate": "model.layers.{i}.mlp.gate_proj.weight", "w_up": "model.layers.{i}.mlp.up_proj.weight",
    "w_down": "model.layers.{i}.mlp.down_proj.weight", "bq": "model.layers.{i}.self_attn.q_proj.bias",
    "bk": "model.layers.{i}.self_attn.k_proj.bias", "bv": "model.layers.{i}.self_attn.v_proj.bias",
}
LINEAR_KEYS = ("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down")
BIAS_KEYS = ("bq", "bk", "bv")


def tensor_names(scheme):
    return (GGUF_TOP, GGUF_LAYER) if scheme == "gguf" else (HF_TOP, HF_LAYER)


def expected_shapes(spec):
    """Tensor shapes in file layout: linear weights are (out, in)."""
    d, h, kv, hd = spec["hidden"], spec["heads"], spec["kv_heads"], spec["head_dim"]
    return {
        "wq": (h * hd, d), "wk": (kv * hd, d), "wv": (kv * hd, d), "wo": (d, h * hd),
        "w_gate": (spec["ffn"], d), "w_up": (spec["ffn"], d), "w_down": (d, spec["ffn"]),
        "rms1": (d,), "rms2": (d,), "bq": (h * hd,), "bk": (kv * hd,), "bv": (kv * hd,),
        "embed": (spec["vocab"], d), "rms_f": (d,), "lm_head": (spec["vocab"], d),
    }


def layer_keys(spec):
    keys = ["rms1", "wq", "wk", "wv", "wo", "rms2", "w_gate", "w_up", "w_down"]
    if spec["qkv_bias"]:
        keys += list(BIAS_KEYS)
    return keys


def required_tensors(spec, scheme):
    top, layer = tensor_names(scheme)
    names = [top["embed"], top["rms_f"]]
    if not spec["tie_embeddings"]:
        names.append(top["lm_head"])
    for i in range(spec["layers"]):
        names += [layer[key].format(i=i) for key in layer_keys(spec)]
    return names


def unpermute_heads(arr, n_heads, xp):
    """Undo llama.cpp's RoPE permutation of q and k (llama architecture GGUF only)."""
    shape = arr.shape
    grouped = arr.reshape((n_heads, shape[0] // n_heads // 2, 2) + tuple(shape[1:]))
    return xp.swapaxes(grouped, 1, 2).reshape(shape)


def load_array(src, name, xp, dt, expect=None, chunk=1 << 26):
    """One tensor as an ``xp`` array of dtype ``dt``, converted chunk by chunk over rows."""
    shape = tuple(src.shape(name))
    if expect is not None and shape != tuple(expect):
        raise ValueError("%s: shape %s, expected %s" % (name, shape, tuple(expect)))
    step = max(1, chunk // _row_elems(shape))
    parts = [xp.asarray(src.rows(name, lo, min(shape[0], lo + step)), dtype=dt) for lo in range(0, shape[0], step)]
    return parts[0] if len(parts) == 1 else xp.concatenate(parts, axis=0)


def load_params(spec, src, scheme, xp, dt, permute_qk=False, log=None):
    """Parameters in the layout the worker model uses: linear weights (in, out), layers stacked."""
    top, layer = tensor_names(scheme)
    shapes = expected_shapes(spec)
    keys = layer_keys(spec)
    stacks = {key: [] for key in keys}
    for i in range(spec["layers"]):
        for key in keys:
            arr = load_array(src, layer[key].format(i=i), xp, dt, shapes[key])
            if permute_qk and key in ("wq", "bq"):
                arr = unpermute_heads(arr, spec["heads"], xp)
            if permute_qk and key in ("wk", "bk"):
                arr = unpermute_heads(arr, spec["kv_heads"], xp)
            if key in LINEAR_KEYS:
                arr = xp.transpose(arr)
            stacks[key].append(arr)
        if log is not None and ((i + 1) % 4 == 0 or i + 1 == spec["layers"]):
            log("loaded layer %d/%d" % (i + 1, spec["layers"]))
    params = {
        "embed": load_array(src, top["embed"], xp, dt, shapes["embed"]),
        "rms_f": load_array(src, top["rms_f"], xp, dt, shapes["rms_f"]),
        "layers": {key: xp.stack(stacks[key]) for key in keys},
    }
    if not spec["tie_embeddings"]:
        params["lm_head"] = xp.transpose(load_array(src, top["lm_head"], xp, dt, shapes["lm_head"]))
    return params
'''

WEIGHTS_SRC = "GGML = " + repr(GGML_TYPES) + "\n" + WEIGHTS_BODY

_WEIGHTS_NS: dict[str, Any] | None = None


def weights_ns() -> dict[str, Any]:
    """The weights module, executed once. It needs numpy."""
    global _WEIGHTS_NS
    if _WEIGHTS_NS is None:
        namespace: dict[str, Any] = {}
        try:
            exec(compile(WEIGHTS_SRC, "<weights>", "exec"), namespace)
        except ImportError as exc:
            raise PrerequisiteError(f"numpy is required to read model weights: {exc}") from exc
        _WEIGHTS_NS = namespace
    return _WEIGHTS_NS


WORKER_MAIN = r'''

import contextlib
import inspect
import json
import sys
import time
import traceback
from functools import partial


def fail(message, code=1):
    print(message, flush=True)
    raise SystemExit(code)


def is_rocm(dev):
    platform = str(getattr(dev, "platform", "")).lower()
    version = str(getattr(getattr(dev, "client", None), "platform_version", "")).lower()
    return platform == "rocm" or "rocm" in version or "hip" in version


def read_maps():
    try:
        with open("/proc/self/maps", "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return ""


def build(spec, jax, jnp):
    dt = getattr(jnp, spec["dtype"])
    L, D, H, KV = spec["layers"], spec["hidden"], spec["heads"], spec["kv_heads"]
    HD, FF, V = spec["head_dim"], spec["ffn"], spec["vocab"]
    eps, theta = float(spec["rms_eps"]), float(spec["rope_theta"])
    bias, tie = bool(spec["qkv_bias"]), bool(spec["tie_embeddings"])
    group = H // KV

    def rand(key, shape):
        @jax.jit
        def make(k):
            return jax.random.normal(k, shape, dtype=dt) * jnp.asarray(0.02, dtype=dt)

        out = make(key)
        out.block_until_ready()
        return out

    def init(key):
        ks = list(jax.random.split(key, 12))
        layers = {
            "wq": rand(ks[0], (L, D, H * HD)),
            "wk": rand(ks[1], (L, D, KV * HD)),
            "wv": rand(ks[2], (L, D, KV * HD)),
            "wo": rand(ks[3], (L, H * HD, D)),
            "w_gate": rand(ks[4], (L, D, FF)),
            "w_up": rand(ks[5], (L, D, FF)),
            "w_down": rand(ks[6], (L, FF, D)),
            "rms1": jnp.ones((L, D), dt),
            "rms2": jnp.ones((L, D), dt),
        }
        if bias:
            layers["bq"] = rand(ks[7], (L, H * HD))
            layers["bk"] = rand(ks[8], (L, KV * HD))
            layers["bv"] = rand(ks[9], (L, KV * HD))
        params = {"embed": rand(ks[10], (V, D)), "rms_f": jnp.ones((D,), dt), "layers": layers}
        if not tie:
            params["lm_head"] = rand(ks[11], (D, V))
        return params

    def rms(x, w):
        xf = x.astype(jnp.float32)
        var = jnp.mean(xf * xf, axis=-1, keepdims=True)
        return (xf * jax.lax.rsqrt(var + eps)).astype(x.dtype) * w

    def rope_tables(pos):
        inv = 1.0 / jnp.power(theta, jnp.arange(0, HD, 2, dtype=jnp.float32) / HD)
        ang = pos.astype(jnp.float32)[:, None] * inv[None, :]
        emb = jnp.concatenate([ang, ang], axis=-1)
        return jnp.cos(emb)[None, None], jnp.sin(emb)[None, None]

    def rope(x, cos, sin):
        xf = x.astype(jnp.float32)
        half = HD // 2
        rot = jnp.concatenate([-xf[..., half:], xf[..., :half]], axis=-1)
        return (xf * cos + rot * sin).astype(x.dtype)

    def project(h, w):
        q, k, v = h @ w["wq"], h @ w["wk"], h @ w["wv"]
        if bias:
            q, k, v = q + w["bq"], k + w["bk"], v + w["bv"]
        b, s, _ = h.shape
        q = q.reshape(b, s, H, HD).transpose(0, 2, 1, 3)
        k = k.reshape(b, s, KV, HD).transpose(0, 2, 1, 3)
        v = v.reshape(b, s, KV, HD).transpose(0, 2, 1, 3)
        return q, k, v

    def attend(q, k, v, mask):
        k = jnp.repeat(k, group, axis=1)
        v = jnp.repeat(v, group, axis=1)
        logits = jnp.einsum("bhqd,bhkd->bhqk", q.astype(jnp.float32), k.astype(jnp.float32))
        logits = jnp.where(mask, logits * (HD ** -0.5), -1e30)
        probs = jax.nn.softmax(logits, axis=-1).astype(q.dtype)
        return jnp.einsum("bhqk,bhkd->bhqd", probs, v)

    def finish(x, ctx, w):
        b, _, s, _ = ctx.shape
        ctx = ctx.transpose(0, 2, 1, 3).reshape(b, s, H * HD)
        x = x + ctx @ w["wo"]
        h = rms(x, w["rms2"])
        gate = jax.nn.silu(h @ w["w_gate"])
        return x + (gate * (h @ w["w_up"])) @ w["w_down"]

    def head(params, x):
        h = rms(x[:, -1, :], params["rms_f"])
        w = params["embed"].T if tie else params["lm_head"]
        logits = (h @ w).astype(jnp.float32)
        return jnp.argmax(logits, axis=-1).astype(jnp.int32), jnp.all(jnp.isfinite(logits))

    @partial(jax.jit, static_argnums=(2,))
    def prefill(params, tokens, max_seq):
        s = tokens.shape[1]
        x = params["embed"][tokens]
        pos = jnp.arange(s, dtype=jnp.int32)
        cos, sin = rope_tables(pos)
        mask = (pos[None, :] <= pos[:, None])[None, None]

        def body(h, w):
            q, k, v = project(rms(h, w["rms1"]), w)
            q, k = rope(q, cos, sin), rope(k, cos, sin)
            h = finish(h, attend(q, k, v, mask), w)
            pad = [(0, 0), (0, 0), (0, max_seq - s), (0, 0)]
            return h, (jnp.pad(k, pad), jnp.pad(v, pad))

        x, (kc, vc) = jax.lax.scan(body, x, params["layers"])
        tok, finite = head(params, x)
        return tok, kc, vc, finite

    @partial(jax.jit, donate_argnums=(2, 3))
    def decode(params, tok, kc, vc, pos):
        x = params["embed"][tok[:, None]]
        cos, sin = rope_tables(pos[None])
        mask = (jnp.arange(kc.shape[3], dtype=jnp.int32) <= pos)[None, None, None, :]
        zero = jnp.int32(0)

        def body(h, xs):
            w, k_l, v_l = xs
            q, k, v = project(rms(h, w["rms1"]), w)
            q, k = rope(q, cos, sin), rope(k, cos, sin)
            k_l = jax.lax.dynamic_update_slice(k_l, k, (zero, zero, pos, zero))
            v_l = jax.lax.dynamic_update_slice(v_l, v, (zero, zero, pos, zero))
            return finish(h, attend(q, k_l, v_l, mask), w), (k_l, v_l)

        x, (kc, vc) = jax.lax.scan(body, x, (params["layers"], kc, vc))
        tok, finite = head(params, x)
        return tok, kc, vc, finite

    return init, prefill, decode


def run_pass(jax, jnp, prefill, decode, params, prompt, steps, annotate):
    """Prefill, then ``steps`` single-token decodes. Returns (token ids, all finite, timing)."""
    seq = prompt.shape[1]
    ids, finite_all = [], True
    decode_step_ms = []

    def span(kind, step=None):
        if not annotate:
            return contextlib.nullcontext()
        if kind == "prefill":
            return jax.profiler.TraceAnnotation(ANNOT_PREFILL)
        return jax.profiler.StepTraceAnnotation(ANNOT_DECODE, step_num=step)

    pass_t0 = time.perf_counter()
    with span("prefill"):
        t0 = time.perf_counter()
        out = prefill(params, prompt, seq + steps)
        jax.block_until_ready(out)
        prefill_ms = (time.perf_counter() - t0) * 1000.0
    tok, kc, vc, finite = out
    ids.append(int(tok[0]))
    finite_all = finite_all and bool(finite)
    for step in range(steps):
        with span("decode", step):
            t0 = time.perf_counter()
            out = decode(params, tok, kc, vc, jnp.int32(seq + step))
            jax.block_until_ready(out)
            decode_step_ms.append((time.perf_counter() - t0) * 1000.0)
        tok, kc, vc, finite = out
        ids.append(int(tok[0]))
        finite_all = finite_all and bool(finite)
    total_ms = (time.perf_counter() - pass_t0) * 1000.0
    return ids, finite_all, {
        "prefill_ms": prefill_ms,
        "decode_step_ms": decode_step_ms,
        "total_ms": total_ms,
    }


def short(exc):
    lines = str(exc).splitlines()
    return type(exc).__name__ + ": " + (lines[0][:160] if lines else "")


class Tok:
    def __init__(self, encode, decode):
        self.encode = encode
        self.decode = decode


BPE_PATTERNS = {
    "gpt2": r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+",
    "qwen2": (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ),
    "llama-bpe": (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ),
}


def gguf_bpe_tokenizer(bpe):
    """Byte-level BPE tokenizer built from the vocabulary stored in a GGUF. Needs only ``tokenizers``."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

    vocab = {token: index for index, token in enumerate(bpe["tokens"])}
    merges = [tuple(entry.split(" ", 1)) for entry in bpe["merges"]]
    raw = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    raw.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(BPE_PATTERNS[bpe["pre"]]), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    raw.decoder = decoders.ByteLevel()
    control = {index for index, kind in enumerate(bpe.get("types") or []) if kind == 3}
    bos = bpe["bos"] if bpe.get("add_bos") and bpe.get("bos") is not None else None

    def encode(text):
        return ([bos] if bos is not None else []) + list(raw.encode(text).ids)

    return Tok(encode, lambda ids: raw.decode([i for i in ids if i not in control]))


def load_tokenizer(tk):
    """A tokenizer for the prompt, or None. A ``required`` tokenizer that fails is a prerequisite error."""
    errors = []
    if tk.get("bpe"):
        try:
            return gguf_bpe_tokenizer(tk["bpe"])
        except Exception as exc:  # noqa: BLE001
            errors.append("gguf vocabulary: " + short(exc))
    try:
        from transformers import AutoTokenizer

        if tk.get("gguf_file"):
            hf = AutoTokenizer.from_pretrained(tk["path"], gguf_file=tk["gguf_file"])
        else:
            hf = AutoTokenizer.from_pretrained(tk["path"])
        return Tok(lambda text: list(hf(text)["input_ids"]), lambda ids: hf.decode(ids, skip_special_tokens=True))
    except Exception as exc:  # noqa: BLE001
        errors.append("transformers: " + short(exc))
    if not tk.get("gguf_file"):
        try:
            from tokenizers import Tokenizer

            raw = Tokenizer.from_file(os.path.join(tk["path"], "tokenizer.json"))
            return Tok(lambda text: list(raw.encode(text).ids), lambda ids: raw.decode(ids))
        except Exception as exc:  # noqa: BLE001
            errors.append("tokenizers: " + short(exc))
    message = "; ".join(errors)
    if tk.get("required"):
        fail("PREREQUISITE: tokenizer " + str(tk["path"]) + " is not usable: " + message, 2)
    print("tokenizer=failed " + message, flush=True)
    return None


def nonfinite_tensors(jax, jnp, params):
    bad = []
    flat, _ = jax.tree_util.tree_flatten_with_path(params)
    for path, leaf in flat:
        if not bool(jnp.all(jnp.isfinite(leaf))):
            bad.append(jax.tree_util.keystr(path))
    return bad


def main():
    spec = json.load(open(SPEC_PATH, "r", encoding="utf-8"))
    try:
        import jax
        import jax.numpy as jnp
        import jax.profiler
    except Exception as exc:  # noqa: BLE001
        fail("PREREQUISITE: jax import failed: " + str(exc), 2)

    devices = jax.devices()
    print("jax=" + jax.__version__, flush=True)
    print("devices=" + ", ".join(str(d) for d in devices), flush=True)
    if not devices or not is_rocm(devices[0]):
        fail("FAIL JAX backend is not ROCm: platform=" + (str(devices[0].platform) if devices else "none"))
    if len(devices) != 1:
        fail("FAIL expected one visible GPU, JAX sees " + str(len(devices)))

    steps = int(spec["max_new_tokens"]) - 1
    print("model=" + spec["name"], flush=True)
    print("params_b=%.3f" % (spec["param_count"] / 1e9), flush=True)
    init, prefill, decode = build(spec, jax, jnp)
    dt = getattr(jnp, spec["dtype"])
    weights = spec["weights"]
    started = time.perf_counter()
    if weights["kind"] == "random":
        print("weights=random dtype=%s quant_in_run=none" % spec["dtype"], flush=True)
        params = init(jax.random.key(int(spec["seed"])))
    else:
        if weights["kind"] == "gguf":
            src = GgufSource(weights["path"], weights["tensors"])
            scheme, permute = "gguf", weights.get("arch") == "llama"
        else:
            src = SafetensorsSource(weights["files"])
            scheme, permute = "hf", False
        print(
            "weights=%s dtype=%s source_quant=%s quant_in_run=none"
            % (weights["kind"], spec["dtype"], weights.get("quant") or "none"),
            flush=True,
        )
        try:
            params = load_params(spec, src, scheme, jnp, dt, permute, lambda message: print(message, flush=True))
        except (ValueError, KeyError, OSError) as exc:
            fail("FAIL loading weights: " + short(exc))
        del src
    jax.block_until_ready(params)
    bad = nonfinite_tensors(jax, jnp, params)
    if bad:
        fail("FAIL non-finite values in the weights: " + ", ".join(bad[:5]))
    print("init_done=yes init_s=%.1f" % (time.perf_counter() - started), flush=True)

    tokenizer_kind = spec["tokenizer"].get("kind", "none") if weights["kind"] != "random" else "none"
    tok = load_tokenizer(spec["tokenizer"]) if tokenizer_kind != "none" else None
    if tok is not None:
        ids = tok.encode(spec["prompt_text"])
        if not ids or min(ids) < 0 or max(ids) >= int(spec["vocab"]):
            fail("FAIL tokenizer ids do not fit the model vocabulary of %d" % int(spec["vocab"]))
        prompt = jnp.asarray([ids], dtype=jnp.int32)
        print("tokenizer=" + tokenizer_kind, flush=True)
        print("prompt_text=" + json.dumps(spec["prompt_text"]), flush=True)
        print("prompt_tokens=%d" % len(ids), flush=True)
    else:
        if tokenizer_kind == "none":
            print("tokenizer=none", flush=True)
        prompt = ((jnp.arange(int(spec["prompt_len"]), dtype=jnp.int32) % 997) + 1)[None, :]
    started = time.perf_counter()
    ids_plain, finite_plain, _ = run_pass(jax, jnp, prefill, decode, params, prompt, steps, False)
    print("warmup_s=%.1f" % (time.perf_counter() - started), flush=True)
    print("tokens_untraced=" + ",".join(str(i) for i in ids_plain), flush=True)

    trace_enabled = bool(spec.get("trace_enabled", True))
    annotate_enabled = bool(spec.get("annotate", True))
    want_perfetto = bool(spec.get("perfetto", True))
    post_pass = bool(spec.get("post_pass", False))
    print("trace_enabled=" + ("yes" if trace_enabled else "no"), flush=True)
    print("annotate_enabled=" + ("yes" if annotate_enabled else "no"), flush=True)

    logdir = spec["logdir"]
    options = inspect.signature(jax.profiler.start_trace).parameters
    kwargs = {}
    perfetto = want_perfetto and ("create_perfetto_trace" in options)
    if "create_perfetto_trace" in options:
        kwargs["create_perfetto_trace"] = bool(perfetto)
    if "create_perfetto_link" in options:
        kwargs["create_perfetto_link"] = False
    print("perfetto_requested=" + ("yes" if (trace_enabled and perfetto) else "no"), flush=True)

    libs = list(rocm_profiler_libs(read_maps()))
    start_trace_s = 0.0
    stop_trace_s = 0.0
    if trace_enabled:
        t_start = time.perf_counter()
        jax.profiler.start_trace(logdir, **kwargs)
        start_trace_s = time.perf_counter() - t_start
        print("trace_started=yes", flush=True)
        for lib in rocm_profiler_libs(read_maps()):
            if lib not in libs:
                libs.append(lib)
        try:
            ids_traced, finite_traced, timing = run_pass(
                jax, jnp, prefill, decode, params, prompt, steps, annotate_enabled
            )
            for lib in rocm_profiler_libs(read_maps()):
                if lib not in libs:
                    libs.append(lib)
        finally:
            t_stop = time.perf_counter()
            jax.profiler.stop_trace()
            stop_trace_s = time.perf_counter() - t_stop
        print("trace_stopped=yes", flush=True)
    else:
        ids_traced, finite_traced, timing = run_pass(
            jax, jnp, prefill, decode, params, prompt, steps, annotate_enabled
        )
        for lib in rocm_profiler_libs(read_maps()):
            if lib not in libs:
                libs.append(lib)

    print("start_trace_s=%.6f" % start_trace_s, flush=True)
    print("stop_trace_s=%.6f" % stop_trace_s, flush=True)
    print("prefill_ms=%.6f" % timing["prefill_ms"], flush=True)
    print("decode_step_ms=" + ",".join("%.6f" % v for v in timing["decode_step_ms"]), flush=True)
    print("pass_total_ms=%.6f" % timing["total_ms"], flush=True)

    if post_pass:
        ids_post, finite_post, post_timing = run_pass(jax, jnp, prefill, decode, params, prompt, steps, False)
        finite_traced = finite_traced and finite_post
        if ids_post != ids_plain:
            fail("FAIL post-trace token ids differ from the untraced pass")
        print("post_prefill_ms=%.6f" % post_timing["prefill_ms"], flush=True)
        print("post_decode_step_ms=" + ",".join("%.6f" % v for v in post_timing["decode_step_ms"]), flush=True)
        print("post_pass_total_ms=%.6f" % post_timing["total_ms"], flush=True)

    print("rocm_profiler_libs=" + ";".join(libs), flush=True)
    print("tokens_traced=" + ",".join(str(i) for i in ids_traced), flush=True)
    print("logits_finite=" + ("yes" if finite_plain and finite_traced else "no"), flush=True)
    if not (finite_plain and finite_traced):
        fail("FAIL logits are not finite")
    if ids_plain != ids_traced:
        fail("FAIL traced token ids differ from the untraced pass")
    print("decode_steps=" + str(steps), flush=True)
    if tok is not None:
        print("generated_text=" + json.dumps(tok.decode(ids_traced)), flush=True)
    print("inference_done tokens=" + ",".join(str(i) for i in ids_traced), flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001
        traceback.print_exc()
        lines = str(exc).splitlines()
        print("FAIL worker exception: " + type(exc).__name__ + ": " + (lines[0] if lines else ""), flush=True)
        sys.exit(1)
'''


def worker_source(spec_path: Path) -> str:
    header = (
        f"ANNOT_PREFILL = {ANNOT_PREFILL!r}\n" f"ANNOT_DECODE = {ANNOT_DECODE!r}\n" f"SPEC_PATH = {str(spec_path)!r}\n"
    )
    return header + MAPS_HELPER_SRC + WEIGHTS_SRC + WORKER_MAIN


# --------------------------------------------------------------------------
# Output checks
# --------------------------------------------------------------------------


def worker_line(output: str, key: str) -> str | None:
    matches = re.findall(rf"(?m)^{re.escape(key)}=(.*)$", output)
    return matches[-1].strip() if matches else None


def check_inference_done(output: str) -> str:
    match = re.search(r"(?m)^\s*inference_done\s+tokens=(\d+(?:,\d+)*)\s*$", output)
    if not match:
        raise CheckError("FAIL inference_done line missing")
    return match.group(1)


def check_backend(output: str) -> list[str]:
    """The ROCm profiling libraries the JAX process had loaded after start_trace."""
    raw = worker_line(output, "rocm_profiler_libs")
    libs = [item for item in (raw or "").split(";") if item]
    if not libs:
        raise CheckError(
            "FAIL no ROCm profiling library (rocprofiler-sdk, roctracer) was loaded after "
            "jax.profiler.start_trace. This JAX build did not trace through a ROCm tool"
        )
    names = []
    for lib in libs:
        base = Path(lib).name
        if base.startswith("librocprofiler-sdk"):
            names.append("rocprofiler-sdk")
        elif base.startswith("libroctracer64"):
            names.append("roctracer")
        else:
            names.append("rocprofiler")
    return [f"backend={'+'.join(sorted(set(names)))}"] + [f"backend_lib={lib}" for lib in libs]


def check_tokens(output: str, expected: int) -> None:
    plain = worker_line(output, "tokens_untraced")
    traced = worker_line(output, "tokens_traced")
    if not plain or not traced:
        raise CheckError("FAIL worker did not print both token lists")
    if plain != traced:
        raise CheckError("FAIL traced token ids differ from the untraced pass")
    if len(traced.split(",")) != expected:
        raise CheckError(f"FAIL expected {expected} token ids, got {len(traced.split(','))}")
    if worker_line(output, "logits_finite") != "yes":
        raise CheckError("FAIL logits are not finite")


def read_chrome_trace(path: Path) -> list[dict[str, Any]]:
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
            data = json.load(handle)
    except (OSError, EOFError, ValueError) as exc:
        raise CheckError(f"FAIL {path.name} is not a readable gzip JSON trace: {exc}") from exc
    events = data.get("traceEvents") if isinstance(data, dict) else data
    if not isinstance(events, list):
        raise CheckError(f"FAIL {path.name} has no traceEvents list")
    return [event for event in events if isinstance(event, dict)]


def _duration(event: Mapping[str, Any]) -> float:
    try:
        return float(event.get("dur") or 0)
    except (TypeError, ValueError):
        return 0.0


@dataclass(frozen=True)
class Dispatch:
    """One GPU kernel dispatch of the chrome trace. Times are microseconds."""

    name: str
    start: float | None  # None when the event has no usable ts
    dur: float
    pid: Any
    tid: Any
    details: str


@dataclass
class GpuEvents:
    dispatches: list[Dispatch]
    devices: dict[Any, str]  # pid -> process name
    streams: dict[tuple[Any, Any], str]  # (pid, tid) -> thread name
    event_count: int  # complete events on the GPU processes, kernels or not


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def gpu_kernel_dispatches(events: Sequence[Mapping[str, Any]]) -> GpuEvents:
    """The GPU processes of a chrome trace and their kernel dispatches.

    A dispatch is a complete (``X``) event on a ``/device:GPU`` process with
    ``dur`` > 0 whose args carry ``kernel_details``. Memory copies and
    memsets on the same process do not carry it.
    """
    devices = {
        event.get("pid"): str((event.get("args") or {}).get("name", ""))
        for event in events
        if event.get("ph") == "M"
        and event.get("name") == "process_name"
        and GPU_PROCESS in str((event.get("args") or {}).get("name", ""))
    }
    streams = {
        (event.get("pid"), event.get("tid")): str((event.get("args") or {}).get("name", ""))
        for event in events
        if event.get("ph") == "M" and event.get("name") == "thread_name" and event.get("pid") in devices
    }
    dispatches: list[Dispatch] = []
    count = 0
    for event in events:
        if event.get("ph") != "X" or event.get("pid") not in devices:
            continue
        count += 1
        args = event.get("args")
        dur = _duration(event)
        if dur > 0 and isinstance(args, dict) and KERNEL_KEY in args:
            dispatches.append(
                Dispatch(
                    str(event.get("name") or ""),
                    _number(event.get("ts")),
                    dur,
                    event.get("pid"),
                    event.get("tid"),
                    str(args[KERNEL_KEY]),
                )
            )
    return GpuEvents(dispatches, devices, streams, count)


def annotation_spans(
    events: Sequence[Mapping[str, Any]], gpu_pids: Any
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """(start, end) of the prefill and decode annotations, taken from the host side."""
    prefill: list[tuple[float, float]] = []
    decode: list[tuple[float, float]] = []
    for event in events:
        if event.get("ph") != "X" or event.get("pid") in gpu_pids:
            continue
        name = str(event.get("name", ""))
        if name == ANNOT_PREFILL:
            target = prefill
        elif name.startswith(ANNOT_DECODE):
            target = decode
        else:
            continue
        start = _number(event.get("ts"))
        if start is not None:
            target.append((start, start + _duration(event)))
    return prefill, decode


# Rough grouping by kernel name. XLA and the BLAS libraries name kernels freely,
# so this is a summary aid and never decides a verdict, except that a GEMM is expected.
KERNEL_CATEGORIES = (
    ("gemm", ("gemm", "cijk_", "hipblaslt", "rocblas", "gemv", "matmul", "dot")),
    ("attention", ("attention", "softmax", "flash", "fmha")),
    ("reduction", ("reduce", "reduction", "rms", "norm")),
    ("data_movement", ("copy", "memcpy", "memset", "transpose", "concatenate", "slice", "gather", "scatter")),
    ("elementwise", ("fusion", "loop_", "input_", "elementwise", "wrapped_")),
)
_LAUNCH_NUMBER = r"(\d+)(?:[,x](\d+))?(?:[,x](\d+))?"
LAUNCH_GRID = re.compile(r"grid:\s*" + _LAUNCH_NUMBER)
LAUNCH_BLOCK = re.compile(r"block:\s*" + _LAUNCH_NUMBER)
MAX_BLOCK_THREADS = 1024  # AMD GPUs cannot launch a larger work-group


def kernel_category(name: str) -> str:
    lowered = name.lower()
    for category, words in KERNEL_CATEGORIES:
        if any(word in lowered for word in words):
            return category
    return "other"


def launch_dims(pattern: re.Pattern[str], details: str) -> tuple[int, int, int] | None:
    match = pattern.search(details)
    if not match:
        return None
    x, y, z = (int(group) if group else 1 for group in match.groups())
    return x, y, z


def _union_us(intervals: Sequence[tuple[float, float]]) -> float:
    """Total length covered by a set of intervals."""
    total, edge = 0.0, None
    for begin, end in sorted(intervals):
        if edge is None or begin > edge:
            total += end - begin
            edge = end
        elif end > edge:
            total += end - edge
            edge = end
    return total


def _span_index(spans: Sequence[tuple[float, float, str]], starts: Sequence[float], begin: float, end: float) -> int:
    """Index of the span a kernel overlaps most, or -1. Spans are sequential, so two candidates suffice."""
    position = bisect.bisect_right(starts, begin) - 1
    best, best_overlap = -1, 0.0
    for index in (position, position + 1):
        if 0 <= index < len(spans):
            overlap = min(end, spans[index][1]) - max(begin, spans[index][0])
            if overlap > best_overlap:
                best, best_overlap = index, overlap
    return best


def summarize_dispatches(
    gpu: GpuEvents, prefill: Sequence[tuple[float, float]], decode: Sequence[tuple[float, float]]
) -> dict[str, Any]:
    """Counts, times, phases, categories, and launch sizes of the dispatches. Starts must be set."""
    spans = sorted([(s, e, "prefill") for s, e in prefill] + [(s, e, "decode") for s, e in decode])
    starts = [span[0] for span in spans]
    step_of = {index: n for n, index in enumerate(i for i, span in enumerate(spans) if span[2] == "decode")}
    steps = [0] * len(decode)
    phases: dict[str, dict[str, Any]] = {
        "prefill": {
            "spans": len(prefill),
            "dispatches": 0,
            "kernel_time_us": 0.0,
            "wall_us": sum(e - s for s, e in prefill),
        },
        "decode": {
            "spans": len(decode),
            "dispatches": 0,
            "kernel_time_us": 0.0,
            "wall_us": sum(e - s for s, e in decode),
        },
        "outside": {"dispatches": 0, "kernel_time_us": 0.0},
    }
    kernels: dict[str, list[float]] = {}  # name -> [count, total_us, max_us]
    per_device: dict[Any, list[tuple[float, float]]] = {}
    per_stream: dict[Any, set] = {}
    grids = set()
    max_threads = max_blocks = oversize = with_geometry = 0
    for item in gpu.dispatches:
        begin = item.start if item.start is not None else 0.0
        end = begin + item.dur
        index = _span_index(spans, starts, begin, end)
        label = spans[index][2] if index >= 0 else "outside"
        phases[label]["dispatches"] += 1
        phases[label]["kernel_time_us"] += item.dur
        if label == "decode":
            steps[step_of[index]] += 1
        entry = kernels.setdefault(item.name, [0, 0.0, 0.0])
        entry[0] += 1
        entry[1] += item.dur
        entry[2] = max(entry[2], item.dur)
        per_device.setdefault(item.pid, []).append((begin, end))
        per_stream.setdefault(item.pid, set()).add(item.tid)
        grid, block = launch_dims(LAUNCH_GRID, item.details), launch_dims(LAUNCH_BLOCK, item.details)
        if grid and block:
            with_geometry += 1
            threads = block[0] * block[1] * block[2]
            grids.add((grid, block))
            max_threads = max(max_threads, threads)
            max_blocks = max(max_blocks, grid[0] * grid[1] * grid[2])
            oversize += threads > MAX_BLOCK_THREADS
    phases["decode"].update(
        per_step_min=min(steps) if steps else 0,
        per_step_median=statistics.median(steps) if steps else 0,
        per_step_max=max(steps) if steps else 0,
        steps_without_kernels=sum(1 for n in steps if n == 0),
    )

    total_us = sum(entry[1] for entry in kernels.values())
    table = [
        {
            "name": name,
            "category": kernel_category(name),
            "count": int(c),
            "total_us": t,
            "avg_us": t / c,
            "max_us": m,
            "pct": 100.0 * t / total_us,
        }
        for name, (c, t, m) in sorted(kernels.items(), key=lambda kv: (-kv[1][1], kv[0]))
    ]
    categories: dict[str, dict[str, Any]] = {}
    for row in table:
        cat = categories.setdefault(row["category"], {"category": row["category"], "count": 0, "time_us": 0.0})
        cat["count"] += row["count"]
        cat["time_us"] += row["total_us"]
    for cat in categories.values():
        cat["pct"] = 100.0 * cat["time_us"] / total_us

    devices = []
    for pid, intervals in per_device.items():
        span_us = max(e for _, e in intervals) - min(s for s, _ in intervals)
        busy = _union_us(intervals)
        devices.append(
            {
                "name": gpu.devices.get(pid, str(pid)),
                "dispatches": len(intervals),
                "kernel_time_us": sum(e - s for s, e in intervals),
                "streams": len(per_stream[pid]),
                "active_span_us": span_us,
                "busy_us": busy,
                "busy_pct": 100.0 * busy / span_us if span_us else 100.0,
            }
        )
    devices.sort(key=lambda d: d["name"])
    return {
        "dispatches": len(gpu.dispatches),
        "unique_kernels": len(kernels),
        "kernel_time_us": total_us,
        "streams": sum(len(s) for s in per_stream.values()),
        "devices": devices,
        "phases": phases,
        "launch": {
            "with_geometry": with_geometry,
            "distinct": len(grids),
            "max_block_threads": max_threads,
            "max_grid_blocks": max_blocks,
            "oversize_blocks": oversize,
        },
        "categories": sorted(categories.values(), key=lambda c: -c["time_us"]),
        "kernels": table,
    }


def summary_lines(summary: Mapping[str, Any], top: int = 10) -> list[str]:
    lines = [
        f"gpu_processes={len(summary['devices'])}",
        f"dispatches={summary['dispatches']}",
        f"unique_kernels={summary['unique_kernels']}",
        f"gpu_kernel_time_us={summary['kernel_time_us']:.1f}",
        f"gpu_streams={summary['streams']}",
    ]
    for device in summary["devices"]:
        lines.append(
            f"device {device['name']} dispatches={device['dispatches']} streams={device['streams']} "
            f"kernel_time_us={device['kernel_time_us']:.1f} active_span_us={device['active_span_us']:.1f} "
            f"busy_pct={device['busy_pct']:.1f}"
        )
    phases = summary["phases"]
    for label in ("prefill", "decode"):
        phase = phases[label]
        line = (
            f"phase {label} spans={phase['spans']} dispatches={phase['dispatches']} "
            f"kernel_time_us={phase['kernel_time_us']:.1f} wall_us={phase['wall_us']:.1f}"
        )
        if label == "decode":
            line += (
                f" per_step_min={phase['per_step_min']} per_step_median={phase['per_step_median']:g} "
                f"per_step_max={phase['per_step_max']}"
            )
        lines.append(line)
    lines.append(
        f"phase outside_spans dispatches={phases['outside']['dispatches']} "
        f"kernel_time_us={phases['outside']['kernel_time_us']:.1f}"
    )
    launch = summary["launch"]
    lines.append(
        f"launch geometry={launch['with_geometry']}/{summary['dispatches']} distinct_configs={launch['distinct']} "
        f"max_block_threads={launch['max_block_threads']} max_grid_blocks={launch['max_grid_blocks']}"
    )
    for cat in summary["categories"]:
        lines.append(
            f"kernel_category {cat['category']} count={cat['count']} time_us={cat['time_us']:.1f} pct={cat['pct']:.1f}"
        )
    for rank, row in enumerate(summary["kernels"][:top], start=1):
        lines.append(
            f"top_kernel {rank} count={row['count']} total_us={row['total_us']:.1f} avg_us={row['avg_us']:.2f} "
            f"pct={row['pct']:.1f} {short_name(row['name'])}"
        )
    return lines


def summary_warnings(summary: Mapping[str, Any]) -> list[str]:
    """Findings that do not break the criteria but that a reviewer should read."""
    warnings: list[str] = []
    phases = summary["phases"]
    prefill, decode = phases["prefill"], phases["decode"]
    inside = prefill["dispatches"] + decode["dispatches"]
    if prefill["spans"] + decode["spans"] and not inside:
        warnings.append(
            f"WARN no GPU kernel overlaps a {ANNOT_PREFILL} or {ANNOT_DECODE} span. The GPU and host clocks may "
            "not line up, or the collector dropped the annotations"
        )
    else:
        if prefill["spans"] and not prefill["dispatches"]:
            warnings.append(f"WARN no GPU kernel inside the {ANNOT_PREFILL} span")
        if decode["steps_without_kernels"]:
            warnings.append(
                f"WARN {decode['steps_without_kernels']} of {decode['spans']} {ANNOT_DECODE} spans "
                "contain no GPU kernel"
            )
        elif decode["spans"] > 1 and (decode["per_step_max"] - decode["per_step_min"]) > max(
            2, 0.1 * decode["per_step_median"]
        ):
            warnings.append(
                f"WARN kernels per decode step vary from {decode['per_step_min']} to {decode['per_step_max']}. "
                "Every step runs the same program, so events may have been dropped"
            )
    if len(summary["devices"]) > 1:
        warnings.append(f"WARN dispatches on {len(summary['devices'])} GPUs. One GPU was selected")
    launch = summary["launch"]
    if launch["with_geometry"] < summary["dispatches"]:
        warnings.append(
            f"WARN {summary['dispatches'] - launch['with_geometry']} of {summary['dispatches']} "
            f"{KERNEL_KEY} strings have no grid and block"
        )
    if launch["oversize_blocks"]:
        warnings.append(
            f"WARN {launch['oversize_blocks']} dispatches have more than {MAX_BLOCK_THREADS} threads per block, "
            "which the hardware cannot launch"
        )
    if not any(cat["category"] == "gemm" for cat in summary["categories"]):
        warnings.append(
            "WARN no GEMM-like kernel in the trace. A transformer forward pass is mostly matmuls; "
            "kernel names may differ"
        )
    return warnings


def short_name(name: str, limit: int = 100) -> str:
    return name if len(name) <= limit else name[: limit - 3] + "..."


def check_trace_dir(  # noqa: C901
    root: Path, perfetto_expected: bool, decode_steps: int, summary_path: Path | None = None
) -> list[str]:
    """Apply the file and kernel-dispatch criteria to a jax.profiler log directory.

    Returns the report lines. Lines that start with WARN are findings. With
    ``summary_path`` the full dispatch summary is also written there as JSON.
    """
    if not root.is_dir():
        raise CheckError(f"FAIL trace directory {root} does not exist")
    groups = {
        "xplane": sorted(root.rglob("*.xplane.pb")),
        "trace_json": sorted(root.rglob("*.trace.json.gz")),
        "perfetto": sorted(root.rglob("perfetto_trace.json.gz")),
    }
    lines: list[str] = []
    for label, files in groups.items():
        if label == "perfetto" and not perfetto_expected:
            continue
        if not files:
            raise CheckError(f"FAIL no {label} file under {root}")
        for path in files:
            if path.stat().st_size == 0:
                raise CheckError(f"FAIL {path.name} is empty")
        lines.append(f"{label}_files={len(files)} bytes={sum(p.stat().st_size for p in files)}")

    xplane_gpu = False
    for path in groups["xplane"]:
        if GPU_PROCESS.encode("ascii") in path.read_bytes():
            xplane_gpu = True
            break
    if not xplane_gpu:
        raise CheckError(f"FAIL no xplane.pb contains a {GPU_PROCESS} plane")
    lines.append("xplane_device_gpu=yes")

    warnings: list[str] = []
    perfetto_gpu_events = 0
    if perfetto_expected:
        for path in groups["perfetto"]:
            events = read_chrome_trace(path)
            if not events:
                raise CheckError(f"FAIL {path.name} has no events")
            perfetto_gpu_events += gpu_kernel_dispatches(events).event_count

    merged = GpuEvents([], {}, {}, 0)
    prefill: list[tuple[float, float]] = []
    decode: list[tuple[float, float]] = []
    for path in groups["trace_json"]:
        events = read_chrome_trace(path)
        found = gpu_kernel_dispatches(events)
        merged.dispatches.extend(found.dispatches)
        merged.devices.update(found.devices)
        merged.streams.update(found.streams)
        merged.event_count += found.event_count
        file_prefill, file_decode = annotation_spans(events, found.devices)
        prefill.extend(file_prefill)
        decode.extend(file_decode)
    if not merged.devices:
        raise CheckError(f"FAIL trace.json.gz has no {GPU_PROCESS} process")
    if not merged.dispatches:
        if merged.event_count:
            raise CheckError(
                f"FAIL {merged.event_count} GPU events but none carry {KERNEL_KEY}. "
                "The ROCm collector recorded no kernel dispatches"
            )
        raise CheckError("FAIL GPU process has no events: no kernel dispatches")

    # A dispatch must say what ran and when. Without that the summary would be fiction.
    unusable = [item for item in merged.dispatches if not item.name.strip() or item.start is None or item.start < 0]
    if unusable:
        raise CheckError(
            f"FAIL {len(unusable)} of {len(merged.dispatches)} GPU kernel dispatches have no name or no valid timestamp"
        )
    # Every prefill and decode step launches at least one kernel. Fewer means the collector lost events.
    minimum = decode_steps + 1
    if len(merged.dispatches) < minimum:
        raise CheckError(
            f"FAIL only {len(merged.dispatches)} GPU kernel dispatches for 1 prefill and {decode_steps} decode steps. "
            f"Each step launches at least one kernel ({minimum} expected at minimum). The collector lost events"
        )

    summary = summarize_dispatches(merged, prefill, decode)
    if perfetto_expected and not perfetto_gpu_events:
        warnings.append("WARN perfetto_trace.json.gz has no GPU events, although trace.json.gz has")
    lines.append(f"perfetto_gpu_events={perfetto_gpu_events}" if perfetto_expected else "perfetto=not requested")
    lines.extend(summary_lines(summary))
    lines.append(f"annotation {ANNOT_PREFILL}={len(prefill)} {ANNOT_DECODE}={len(decode)}")
    if len(prefill) != 1 or len(decode) != decode_steps:
        warnings.append(f"WARN expected 1 {ANNOT_PREFILL} and {decode_steps} {ANNOT_DECODE} spans in the trace")
    warnings.extend(summary_warnings(summary))
    lines.extend(warnings)
    if summary_path is not None:
        document = dict(summary, warnings=warnings, trace_files=[str(p) for p in groups["trace_json"]])
        summary_path.write_text(json.dumps(document, indent=2), encoding="utf-8")
        lines.append(f"kernel_summary_json={summary_path}")
    lines.append("check=pass")
    return lines


def enforce_strict(lines: Sequence[str]) -> None:
    """--strict-trace: findings in the trace report fail the case."""
    warnings = [line for line in lines if line.startswith("WARN")]
    if warnings:
        raise CheckError(f"FAIL --strict-trace: {len(warnings)} trace findings. First: {warnings[0][5:]}")


def failure_hint(output: str) -> str:
    lowered = output.lower()
    if "resource_exhausted" in lowered or "out of memory" in lowered:
        return " The GPU ran out of memory. Use a smaller model or a larger GPU."
    if "unknown backend" in lowered or "no visible" in lowered:
        return " JAX could not initialise the ROCm plugin."
    return ""


# --------------------------------------------------------------------------
# Running
# --------------------------------------------------------------------------


def run_streaming(
    cmd: Sequence[str], env: Mapping[str, str], cwd: Path, timeout: float | None = None
) -> tuple[int, str]:
    print("$ " + shlex.join(cmd), flush=True)
    proc = subprocess.Popen(
        list(cmd),
        env=dict(env),
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    timed_out = threading.Event()
    timer: threading.Timer | None = None
    if timeout:

        def kill() -> None:
            timed_out.set()
            proc.kill()

        timer = threading.Timer(timeout, kill)
        timer.daemon = True
        timer.start()
    chunks: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        chunks.append(line)
    code = proc.wait()
    if timer is not None:
        timer.cancel()
    if timed_out.is_set():
        message = f"FAIL worker timed out after {timeout:g}s\n"
        sys.stdout.write(message)
        chunks.append(message)
        code = EXIT_TIMEOUT
    return code, "".join(chunks)


def run_case(args: argparse.Namespace) -> int:  # noqa: C901
    if args.max_new_tokens < 2:
        raise PrerequisiteError("--max-new-tokens must be >= 2 (one from prefill, one or more decode steps)")
    if args.prompt_len < 1:
        raise PrerequisiteError("--prompt-len must be >= 1")
    if not args.model:
        raise PrerequisiteError("--model is required (GGUF file, model directory, Hugging Face id, or preset)")

    rocm = resolve_rocm(args.rocm_path, os.environ)
    work = Path(args.work_dir).expanduser().resolve()
    out_dir = work / "jax_trace"
    work.mkdir(parents=True, exist_ok=True)
    env = build_env(rocm, args.gpu)

    print("===== step 1: one ROCm GPU =====", flush=True)
    print(f"rocm_prefix={rocm}", flush=True)
    print(f"ROCR_VISIBLE_DEVICES={env['ROCR_VISIBLE_DEVICES']}", flush=True)
    print("HIP_VISIBLE_DEVICES, CUDA_VISIBLE_DEVICES, JAX_PLATFORMS, LD_PRELOAD unset", flush=True)
    gfx = detect_gfx(env)
    product = INSTINCT_GFX.get(gfx, "")
    print(f"gfx={gfx}" + (f" ({product})" if product else ""), flush=True)

    print("===== step 2: JAX and ROCm profiling libraries =====", flush=True)
    jax_info = probe_jax(env)
    libs = find_profiler_libs(rocm)
    if not libs:
        raise PrerequisiteError(
            f"none of {', '.join(PROFILER_LIB_GLOBS)} found under {rocm}/lib. "
            "JAX cannot trace through a ROCm profiling tool"
        )
    for lib in libs:
        print(f"rocm_profiler_lib={lib}", flush=True)

    print("===== step 3: model =====", flush=True)
    spec = load_model_spec(args.model)
    params = check_param_range(spec, args.min_params_b, args.max_params_b)
    print(f"model={spec.name} source={spec.source}", flush=True)
    print(
        f"family={spec.family} layers={spec.layers} hidden={spec.hidden} heads={spec.heads} "
        f"kv_heads={spec.kv_heads} head_dim={spec.head_dim} ffn={spec.ffn} vocab={spec.vocab}",
        flush=True,
    )
    print(f"qkv_bias={spec.qkv_bias} tie_embeddings={spec.tie_embeddings}", flush=True)
    print(f"params={params} ({params / 1e9:.2f}B)", flush=True)
    kind, location = classify_model(args.model)
    weights, tokenizer = plan_weights(args.weights, kind, location, spec, args.tokenizer)
    if weights["kind"] == "random":
        print(f"weights=random ({args.dtype}; the output is not meaningful text)", flush=True)
    elif weights["kind"] == "gguf":
        print(
            f"weights=gguf source_quant={spec.quant or 'unknown'} arch={weights['arch']}. "
            f"The script dequantizes to {args.dtype} on the host; the GPU runs {args.dtype} kernels, "
            f"not {spec.quant or 'quantized'} kernels",
            flush=True,
        )
    else:
        print(f"weights=safetensors files={len(weights['files'])} dtype_in_run={args.dtype}", flush=True)
    print(f"tokenizer={tokenizer['kind']}" + (f" path={tokenizer['path']}" if "path" in tokenizer else ""), flush=True)

    print("===== step 4: write worker =====", flush=True)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    spec_path = work / "jax_infer_spec.json"
    spec_doc = asdict(spec)
    spec_doc.update(
        dtype=args.dtype,
        seed=args.seed,
        prompt_len=args.prompt_len,
        max_new_tokens=args.max_new_tokens,
        param_count=params,
        logdir=str(out_dir),
        weights=weights,
        tokenizer=tokenizer,
        prompt_text=args.prompt,
    )
    spec_path.write_text(json.dumps(spec_doc, indent=2), encoding="utf-8")
    script_path = work / "jax_infer_worker.py"
    script_path.write_bytes(worker_source(spec_path).replace("\r\n", "\n").encode("utf-8"))
    print(f"wrote {script_path}", flush=True)

    print("===== step 5: profile =====", flush=True)
    cmd = [sys.executable, str(script_path)]
    code, output = run_streaming(cmd, env, work, args.timeout)
    print(f"exit={code}", flush=True)
    if code != 0:
        prerequisite = next((line for line in output.splitlines() if line.startswith("PREREQUISITE:")), "")
        if prerequisite:
            raise PrerequisiteError(prerequisite.split("PREREQUISITE:", 1)[1].strip())
        print(f"FAIL worker exit={code}.{failure_hint(output)}", flush=True)
        return EXIT_FAIL
    tokens = check_inference_done(output)
    print("inference_done=ok", flush=True)

    print("===== step 6: checks =====", flush=True)
    for line in check_backend(output):
        print(line, flush=True)
    check_tokens(output, args.max_new_tokens)
    print("tokens_match=yes", flush=True)
    for line in check_generated_text(output):
        print(line, flush=True)
    perfetto = worker_line(output, "perfetto_requested") == "yes"
    summary_path = work / "jax_kernel_summary.json"
    trace_lines = check_trace_dir(out_dir, perfetto, args.max_new_tokens - 1, summary_path)
    for line in trace_lines:
        print(line, flush=True)
    if args.strict_trace:
        enforce_strict(trace_lines)

    artifacts = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.stat().st_size > 0)
    print("===== step 7: record =====", flush=True)
    print(f"record rocm_module={os.environ.get('LOADEDMODULES', '')}", flush=True)
    print(f"record ROCM_PATH={rocm}", flush=True)
    print(f"record jax={jax_info.get('jax', '')} jaxlib={jax_info.get('jaxlib', '')}", flush=True)
    print(f"record plugins={jax_info.get('plugins', '')}", flush=True)
    print(f"record gpu={jax_info.get('device', '')}", flush=True)
    print(f"record gfx={gfx}", flush=True)
    print(f"record model={spec.name} params_b={params / 1e9:.2f}", flush=True)
    print(f"record weights={weights['kind']} tokenizer={tokenizer['kind']}", flush=True)
    print(f"record tokens={tokens}", flush=True)
    print(f"record kernel_summary={summary_path}", flush=True)
    print(f"record binary={script_path}", flush=True)
    print("record command=" + shlex.join(cmd), flush=True)
    print("record exit=0", flush=True)
    for artifact in artifacts:
        print(f"record artifact={artifact}", flush=True)
    print(f"RESULT: PASS {CASE}", flush=True)
    return EXIT_PASS


# --------------------------------------------------------------------------
# Overhead measurement tests
# --------------------------------------------------------------------------

SCENARIO_CHOICES = (
    "default",
    "decode_steady_state",
    "prefill_length_sweep",
    "trace_start_stop_cost",
    "idle_and_dormant_overhead",
    "annotation_overhead",
    "all",
)


# Overhead limits. The kernel-trace and sys-trace gates in the rocprofv3 QA tickets are 5% and 15%.
# Decode under a full JAX trace (kernel + host tracing) launches about 50 kernels per ms, so a normal
# 1-2 us per dispatch already costs 5-10%. The 15% limit matches the sys-trace gate. The us/dispatch limit keeps
# the test strict across GPUs.
DECODE_THRESHOLD_PCT = 15.0
DECODE_THRESHOLD_US_PER_DISPATCH = 2.0
PREFILL_THRESHOLD_PCT = 5.0
IDLE_THRESHOLD_PCT = 1.0
ANNOTATION_THRESHOLD_PCT = 2.0


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = min(lo + 1, len(ordered) - 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _parse_float_list(raw: str | None) -> list[float]:
    if not raw:
        return []
    return [float(item.strip()) for item in raw.split(",") if item.strip()]


def _parse_int_csv(raw: str, name: str, minimum: int = 1) -> list[int]:
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            val = int(part)
        except ValueError as exc:
            raise PrerequisiteError(f"{name} must be comma-separated integers, got {raw!r}") from exc
        if val < minimum:
            raise PrerequisiteError(f"{name} entries must be >= {minimum}, got {val}")
        out.append(val)
    if not out:
        raise PrerequisiteError(f"{name} must contain at least one integer")
    return out


def _steady_step_times(step_ms: Sequence[float], drop_steps: int) -> list[float]:
    if not step_ms:
        return []
    drop = min(max(0, drop_steps), max(0, len(step_ms) - 1))
    return list(step_ms[drop:])


def bootstrap_overhead_ci(
    baseline: Sequence[float],
    treatment: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return (overhead_pct, ci_low, ci_high) using median ratio bootstrap (95% CI)."""
    if not baseline or not treatment:
        raise ValueError("baseline and treatment samples must be non-empty")
    med_a = statistics.median(baseline)
    med_b = statistics.median(treatment)
    if med_a <= 0.0:
        raise ValueError("baseline median must be > 0")
    point = (med_b - med_a) / med_a * 100.0
    if len(baseline) == 1 and len(treatment) == 1:
        return point, point, point
    rng = random.Random(seed)
    na, nb = len(baseline), len(treatment)
    deltas: list[float] = []
    for _ in range(n_boot):
        sa = [baseline[rng.randrange(na)] for _ in range(na)]
        sb = [treatment[rng.randrange(nb)] for _ in range(nb)]
        ma = statistics.median(sa)
        mb = statistics.median(sb)
        if ma > 0.0:
            deltas.append((mb - ma) / ma * 100.0)
    if not deltas:
        return point, point, point
    return point, _percentile(deltas, 2.5), _percentile(deltas, 97.5)


def overhead_verdict(overhead_pct: float, ci_low: float, ci_high: float, threshold_pct: float) -> str:
    """PASS if upper CI <= threshold, FAIL if lower CI > threshold, else INCONCLUSIVE."""
    _ = overhead_pct
    if ci_high <= threshold_pct:
        return "PASS"
    if ci_low > threshold_pct:
        return "FAIL"
    return "INCONCLUSIVE"


def worst_verdict(verdicts: Sequence[str]) -> str:
    """FAIL if any failed, else INCONCLUSIVE if any was, else PASS."""
    return next((v for v in ("FAIL", "INCONCLUSIVE") if v in verdicts), "PASS")


def decode_verdicts(
    base_ms: float, overhead_pct: float, ci_low: float, ci_high: float, kernels_per_step: float
) -> tuple[str, str, tuple[float, float, float]]:
    """(percent verdict, us/dispatch verdict, (us/dispatch, CI low, CI high)) for a decode overhead."""
    if kernels_per_step <= 0:
        raise CheckError("FAIL no kernel dispatches per decode step; cannot compute us/dispatch")
    scale = base_ms * 10.0 / kernels_per_step  # percent of a step in ms -> us per dispatch
    per_dispatch = (overhead_pct * scale, ci_low * scale, ci_high * scale)
    return (
        overhead_verdict(overhead_pct, ci_low, ci_high, DECODE_THRESHOLD_PCT),
        overhead_verdict(*per_dispatch, DECODE_THRESHOLD_US_PER_DISPATCH),
        per_dispatch,
    )


def _trace_dir_bytes(root: Path) -> int:
    if not root.exists():
        return 0
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def _prepare_scenario_context(args: argparse.Namespace) -> dict[str, Any]:
    if not args.model:
        raise PrerequisiteError("--model is required (GGUF file, model directory, Hugging Face id, or preset)")
    if args.repeats < 1:
        raise PrerequisiteError("--repeats must be >= 1")
    if args.drop_steps < 0:
        raise PrerequisiteError("--drop-steps must be >= 0")

    rocm = resolve_rocm(args.rocm_path, os.environ)
    work = Path(args.work_dir).expanduser().resolve()
    work.mkdir(parents=True, exist_ok=True)
    env = build_env(rocm, args.gpu)

    print("===== scenario setup: GPU, JAX, model =====", flush=True)
    gfx = detect_gfx(env)
    product = INSTINCT_GFX.get(gfx, "")
    print(f"rocm_prefix={rocm} gfx={gfx}" + (f" ({product})" if product else ""), flush=True)
    jax_info = probe_jax(env)
    libs = find_profiler_libs(rocm)
    if not libs:
        raise PrerequisiteError(
            f"none of {', '.join(PROFILER_LIB_GLOBS)} found under {rocm}/lib. "
            "JAX cannot trace through a ROCm profiling tool"
        )
    spec = load_model_spec(args.model)
    params = check_param_range(spec, args.min_params_b, args.max_params_b)
    kind, location = classify_model(args.model)
    weights, tokenizer = plan_weights(args.weights, kind, location, spec, args.tokenizer)
    print(
        f"model={spec.name} params_b={params / 1e9:.2f} weights={weights['kind']} "
        f"tokenizer={tokenizer['kind']} plugins={jax_info.get('plugins', '')}",
        flush=True,
    )
    return {
        "rocm": rocm,
        "work": work,
        "env": env,
        "gfx": gfx,
        "jax_info": jax_info,
        "spec": spec,
        "params": params,
        "weights": weights,
        "tokenizer": tokenizer,
    }


def _execute_worker(
    ctx: Mapping[str, Any],
    args: argparse.Namespace,
    *,
    scenario_name: str,
    label: str,
    logdir: Path,
    prompt_len: int,
    max_new_tokens: int,
    trace_enabled: bool,
    annotate: bool,
    perfetto: bool,
    post_pass: bool = False,
    extra_env: Mapping[str, str] | None = None,
    force_synthetic: bool = False,
    allow_timeout: bool = False,
) -> dict[str, Any]:
    run_dir = ctx["work"] / "jax_scenarios" / scenario_name / label
    run_dir.mkdir(parents=True, exist_ok=True)
    if logdir.exists():
        shutil.rmtree(logdir)
    logdir.mkdir(parents=True, exist_ok=True)

    weights = {"kind": "random"} if force_synthetic else ctx["weights"]
    tokenizer = {"kind": "none"} if force_synthetic else ctx["tokenizer"]
    spec_doc = asdict(ctx["spec"])
    spec_doc.update(
        dtype=args.dtype,
        seed=args.seed,
        prompt_len=prompt_len,
        max_new_tokens=max_new_tokens,
        param_count=ctx["params"],
        logdir=str(logdir),
        weights=weights,
        tokenizer=tokenizer,
        prompt_text=args.prompt,
        trace_enabled=trace_enabled,
        annotate=annotate,
        perfetto=perfetto,
        post_pass=post_pass,
    )
    spec_path = run_dir / "jax_infer_spec.json"
    spec_path.write_text(json.dumps(spec_doc, indent=2), encoding="utf-8")
    script_path = run_dir / "jax_infer_worker.py"
    script_path.write_bytes(worker_source(spec_path).replace("\r\n", "\n").encode("utf-8"))

    env = dict(ctx["env"])
    if extra_env:
        env.update(extra_env)

    cmd = [sys.executable, str(script_path)]
    t0 = time.perf_counter()
    code, output = run_streaming(cmd, env, run_dir, args.timeout)
    exit_s = time.perf_counter() - t0
    if code != 0:
        prerequisite = next((line for line in output.splitlines() if line.startswith("PREREQUISITE:")), "")
        if prerequisite:
            raise PrerequisiteError(prerequisite.split("PREREQUISITE:", 1)[1].strip())
        if allow_timeout:
            return {
                "label": label,
                "exit_code": code,
                "timed_out": code == EXIT_TIMEOUT,
                "exit_s": exit_s,
                "error": f"worker exit={code}.{failure_hint(output)}",
            }
        raise CheckError(f"FAIL [{scenario_name}/{label}] worker exit={code}.{failure_hint(output)}")

    check_inference_done(output)
    check_tokens(output, max_new_tokens)

    prefill_ms = float(worker_line(output, "prefill_ms") or 0.0)
    decode_step_ms = _parse_float_list(worker_line(output, "decode_step_ms"))
    pass_total_ms = float(worker_line(output, "pass_total_ms") or 0.0)
    start_trace_s = float(worker_line(output, "start_trace_s") or 0.0)
    stop_trace_s = float(worker_line(output, "stop_trace_s") or 0.0)
    post_decode_step_ms = _parse_float_list(worker_line(output, "post_decode_step_ms"))

    dispatches = 0
    trace_bytes = 0
    summary_data: dict[str, Any] = {}
    if trace_enabled:
        check_backend(output)
        perfetto_req = worker_line(output, "perfetto_requested") == "yes"
        summary_path = run_dir / "jax_kernel_summary.json"
        check_trace_dir(logdir, perfetto_req, max_new_tokens - 1, summary_path)
        if summary_path.is_file():
            summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
            dispatches = int(summary_data.get("dispatches", 0))
        trace_bytes = _trace_dir_bytes(logdir)

    return {
        "label": label,
        "exit_code": code,
        "timed_out": False,
        "exit_s": exit_s,
        "prefill_ms": prefill_ms,
        "decode_step_ms": decode_step_ms,
        "pass_total_ms": pass_total_ms,
        "start_trace_s": start_trace_s,
        "stop_trace_s": stop_trace_s,
        "post_decode_step_ms": post_decode_step_ms,
        "dispatches": dispatches,
        "trace_bytes": trace_bytes,
    }


def run_decode_steady_state(ctx: Mapping[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Decode steady-state overhead (launch-bound, interleaved A/B)."""
    print("\n===== Decode steady-state overhead (A/B) =====", flush=True)
    max_tokens = args.max_new_tokens
    steps = max_tokens - 1
    base_steps: list[float] = []
    traced_steps: list[float] = []
    dispatches_list: list[int] = []
    for rep in range(args.repeats):
        print(f"[decode_steady_state] pair {rep + 1}/{args.repeats}: baseline (A) then traced (B)", flush=True)
        res_a = _execute_worker(
            ctx,
            args,
            scenario_name="decode_steady_state",
            label=f"rep{rep}_A_baseline",
            logdir=ctx["work"] / "jax_scenarios" / "decode_steady_state" / f"rep{rep}_A_trace",
            prompt_len=args.prompt_len,
            max_new_tokens=max_tokens,
            trace_enabled=False,
            annotate=False,
            perfetto=False,
        )
        res_b = _execute_worker(
            ctx,
            args,
            scenario_name="decode_steady_state",
            label=f"rep{rep}_B_traced",
            logdir=ctx["work"] / "jax_scenarios" / "decode_steady_state" / f"rep{rep}_B_trace",
            prompt_len=args.prompt_len,
            max_new_tokens=max_tokens,
            trace_enabled=True,
            annotate=True,
            perfetto=True,
        )
        sa = _steady_step_times(res_a["decode_step_ms"], args.drop_steps)
        sb = _steady_step_times(res_b["decode_step_ms"], args.drop_steps)
        base_steps.append(statistics.median(sa))
        traced_steps.append(statistics.median(sb))
        dispatches_list.append(res_b["dispatches"])

    med_a = statistics.median(base_steps)
    med_b = statistics.median(traced_steps)
    p95_a = _percentile(base_steps, 95.0)
    p95_b = _percentile(traced_steps, 95.0)
    ov_pct, ci_lo, ci_hi = bootstrap_overhead_ci(base_steps, traced_steps)
    med_dispatches = statistics.median(dispatches_list) if dispatches_list else 0.0
    kernels_per_step = med_dispatches / max(1, steps)
    pct_verdict, us_verdict, (us_per_dispatch, us_lo, us_hi) = decode_verdicts(
        med_a, ov_pct, ci_lo, ci_hi, kernels_per_step
    )
    verdict = worst_verdict((pct_verdict, us_verdict))
    print(
        f"decode_steady_state baseline_med_ms={med_a:.3f} (p95={p95_a:.3f}) "
        f"traced_med_ms={med_b:.3f} (p95={p95_b:.3f}) "
        f"overhead_pct={ov_pct:+.2f}% ci95=[{ci_lo:+.2f}%, {ci_hi:+.2f}%] "
        f"kernels_per_step={kernels_per_step:.1f} us_per_dispatch={us_per_dispatch:+.2f} "
        f"us_ci95=[{us_lo:+.2f}, {us_hi:+.2f}] "
        f"threshold={DECODE_THRESHOLD_PCT:.1f}% ({pct_verdict}) "
        f"threshold_us={DECODE_THRESHOLD_US_PER_DISPATCH:.1f} ({us_verdict}) verdict={verdict}",
        flush=True,
    )
    return {
        "scenario": "decode_steady_state",
        "description": "Decode steady-state overhead (launch-bound, A/B)",
        "repeats": args.repeats,
        "decode_steps": steps,
        "drop_steps": args.drop_steps,
        "baseline_med_ms": med_a,
        "baseline_p95_ms": p95_a,
        "traced_med_ms": med_b,
        "traced_p95_ms": p95_b,
        "overhead_pct": ov_pct,
        "ci95_low_pct": ci_lo,
        "ci95_high_pct": ci_hi,
        "kernels_per_step": kernels_per_step,
        "us_per_dispatch": us_per_dispatch,
        "us_per_dispatch_ci95_low": us_lo,
        "us_per_dispatch_ci95_high": us_hi,
        "threshold_pct": DECODE_THRESHOLD_PCT,
        "threshold_us_per_dispatch": DECODE_THRESHOLD_US_PER_DISPATCH,
        "verdict_pct": pct_verdict,
        "verdict_us_per_dispatch": us_verdict,
        "verdict": verdict,
    }


def run_prefill_length_sweep(ctx: Mapping[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Prefill overhead across prompt lengths (compute-bound)."""
    print("\n===== Prefill overhead across prompt lengths (compute-bound) =====", flush=True)
    prompt_lens = _parse_int_csv(args.prefill_lens, "--prefill-lens", minimum=1)
    threshold = PREFILL_THRESHOLD_PCT
    results: list[dict[str, Any]] = []
    verdicts: list[str] = []
    for plen in prompt_lens:
        base_ms: list[float] = []
        traced_ms: list[float] = []
        for rep in range(args.repeats):
            print(f"[prefill_length_sweep] prompt_len={plen} pair {rep + 1}/{args.repeats}", flush=True)
            res_a = _execute_worker(
                ctx,
                args,
                scenario_name="prefill_length_sweep",
                label=f"plen{plen}_rep{rep}_A_baseline",
                logdir=ctx["work"] / "jax_scenarios" / "prefill_length_sweep" / f"plen{plen}_rep{rep}_A_trace",
                prompt_len=plen,
                max_new_tokens=2,
                trace_enabled=False,
                annotate=False,
                perfetto=False,
                force_synthetic=True,
            )
            res_b = _execute_worker(
                ctx,
                args,
                scenario_name="prefill_length_sweep",
                label=f"plen{plen}_rep{rep}_B_traced",
                logdir=ctx["work"] / "jax_scenarios" / "prefill_length_sweep" / f"plen{plen}_rep{rep}_B_trace",
                prompt_len=plen,
                max_new_tokens=2,
                trace_enabled=True,
                annotate=True,
                perfetto=True,
                force_synthetic=True,
            )
            base_ms.append(res_a["prefill_ms"])
            traced_ms.append(res_b["prefill_ms"])
        med_a = statistics.median(base_ms)
        med_b = statistics.median(traced_ms)
        ov_pct, ci_lo, ci_hi = bootstrap_overhead_ci(base_ms, traced_ms)
        verdict = overhead_verdict(ov_pct, ci_lo, ci_hi, threshold)
        verdicts.append(verdict)
        print(
            f"prefill_length_sweep prompt_len={plen} baseline_prefill_ms={med_a:.3f} traced_prefill_ms={med_b:.3f} "
            f"overhead_pct={ov_pct:+.2f}% ci95=[{ci_lo:+.2f}%, {ci_hi:+.2f}%] verdict={verdict}",
            flush=True,
        )
        results.append(
            {
                "prompt_len": plen,
                "baseline_prefill_ms": med_a,
                "traced_prefill_ms": med_b,
                "overhead_pct": ov_pct,
                "ci95_low_pct": ci_lo,
                "ci95_high_pct": ci_hi,
                "verdict": verdict,
            }
        )
    overall = "FAIL" if "FAIL" in verdicts else ("INCONCLUSIVE" if "INCONCLUSIVE" in verdicts else "PASS")
    return {
        "scenario": "prefill_length_sweep",
        "description": "Prefill overhead across prompt lengths (compute-bound)",
        "repeats": args.repeats,
        "threshold_pct": threshold,
        "points": results,
        "verdict": overall,
    }


def run_trace_start_stop_cost(ctx: Mapping[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Start/stop trace and serialization cost sweep."""
    print("\n===== Start/stop trace and serialization cost =====", flush=True)
    token_counts = _parse_int_csv(args.sweep_tokens, "--sweep-tokens", minimum=2)
    logdir_modes: list[tuple[str, Path]] = [("work_dir", ctx["work"] / "jax_scenarios" / "trace_start_stop_cost")]
    shm_root = Path("/dev/shm")
    if shm_root.is_dir() and os.access(shm_root, os.W_OK):
        logdir_modes.append(("dev_shm", shm_root / f"jax_trace_cost_{os.getpid()}"))

    rows: list[dict[str, Any]] = []
    hangs = 0
    failures = 0
    try:
        for tokens in token_counts:
            for perfetto in (True, False):
                for loc_name, base_dir in logdir_modes:
                    label = f"tok{tokens}_perfetto{int(perfetto)}_{loc_name}"
                    print(
                        f"[trace_start_stop_cost] tokens={tokens} perfetto={perfetto} logdir={loc_name}",
                        flush=True,
                    )
                    res = _execute_worker(
                        ctx,
                        args,
                        scenario_name="trace_start_stop_cost",
                        label=label,
                        logdir=base_dir / f"{label}_trace",
                        prompt_len=args.prompt_len,
                        max_new_tokens=tokens,
                        trace_enabled=True,
                        annotate=True,
                        perfetto=perfetto,
                        allow_timeout=True,
                    )
                    if res.get("timed_out"):
                        hangs += 1
                    elif res.get("exit_code", 0) != 0:
                        failures += 1
                    row = {
                        "max_new_tokens": tokens,
                        "perfetto": perfetto,
                        "logdir_kind": loc_name,
                        "start_trace_s": res.get("start_trace_s", 0.0),
                        "stop_trace_s": res.get("stop_trace_s", 0.0),
                        "exit_s": res.get("exit_s", 0.0),
                        "dispatches": res.get("dispatches", 0),
                        "trace_bytes": res.get("trace_bytes", 0),
                        "timed_out": bool(res.get("timed_out", False)),
                        "exit_code": int(res.get("exit_code", 0)),
                    }
                    rows.append(row)
                    print(
                        f"trace_start_stop_cost {label} start_s={row['start_trace_s']:.3f} "
                        f"stop_s={row['stop_trace_s']:.3f} exit_s={row['exit_s']:.3f} dispatches={row['dispatches']} "
                        f"bytes={row['trace_bytes']} timed_out={row['timed_out']}",
                        flush=True,
                    )
    finally:
        for loc_name, base_dir in logdir_modes:
            if loc_name == "dev_shm" and base_dir.exists():
                shutil.rmtree(base_dir, ignore_errors=True)

    verdict = "PASS" if (hangs == 0 and failures == 0) else "FAIL"
    return {
        "scenario": "trace_start_stop_cost",
        "description": "Start/stop trace and serialization cost sweep",
        "hangs": hangs,
        "failures": failures,
        "rows": rows,
        "verdict": verdict,
    }


def run_idle_and_dormant_overhead(ctx: Mapping[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Idle SDK and post-trace (dormant) overhead vs no-SDK reference."""
    print("\n===== Idle and leftover (dormant) overhead =====", flush=True)
    max_tokens = args.max_new_tokens
    no_sdk_ms: list[float] = []
    sdk_idle_ms: list[float] = []
    post_trace_ms: list[float] = []
    for rep in range(args.repeats):
        print(f"[idle_and_dormant_overhead] round {rep + 1}/{args.repeats}: no_sdk, sdk_idle, post_trace", flush=True)
        res_no_sdk = _execute_worker(
            ctx,
            args,
            scenario_name="idle_and_dormant_overhead",
            label=f"rep{rep}_no_sdk",
            logdir=ctx["work"] / "jax_scenarios" / "idle_and_dormant_overhead" / f"rep{rep}_no_sdk_trace",
            prompt_len=args.prompt_len,
            max_new_tokens=max_tokens,
            trace_enabled=False,
            annotate=False,
            perfetto=False,
            extra_env={"ROCPROFILER_REGISTER_ENABLED": "0"},
        )
        res_idle = _execute_worker(
            ctx,
            args,
            scenario_name="idle_and_dormant_overhead",
            label=f"rep{rep}_sdk_idle",
            logdir=ctx["work"] / "jax_scenarios" / "idle_and_dormant_overhead" / f"rep{rep}_sdk_idle_trace",
            prompt_len=args.prompt_len,
            max_new_tokens=max_tokens,
            trace_enabled=False,
            annotate=False,
            perfetto=False,
        )
        res_post = _execute_worker(
            ctx,
            args,
            scenario_name="idle_and_dormant_overhead",
            label=f"rep{rep}_post_trace",
            logdir=ctx["work"] / "jax_scenarios" / "idle_and_dormant_overhead" / f"rep{rep}_post_trace",
            prompt_len=args.prompt_len,
            max_new_tokens=max_tokens,
            trace_enabled=True,
            annotate=True,
            perfetto=True,
            post_pass=True,
        )
        no_sdk_ms.append(statistics.median(_steady_step_times(res_no_sdk["decode_step_ms"], args.drop_steps)))
        sdk_idle_ms.append(statistics.median(_steady_step_times(res_idle["decode_step_ms"], args.drop_steps)))
        post_trace_ms.append(statistics.median(_steady_step_times(res_post["post_decode_step_ms"], args.drop_steps)))

    threshold = IDLE_THRESHOLD_PCT
    idle_ov, idle_lo, idle_hi = bootstrap_overhead_ci(no_sdk_ms, sdk_idle_ms)
    post_ov, post_lo, post_hi = bootstrap_overhead_ci(no_sdk_ms, post_trace_ms)
    idle_v = overhead_verdict(idle_ov, idle_lo, idle_hi, threshold)
    post_v = overhead_verdict(post_ov, post_lo, post_hi, threshold)
    overall = (
        "FAIL" if "FAIL" in (idle_v, post_v) else ("INCONCLUSIVE" if "INCONCLUSIVE" in (idle_v, post_v) else "PASS")
    )
    print(
        f"idle_and_dormant_overhead no_sdk_med_ms={statistics.median(no_sdk_ms):.3f} "
        f"sdk_idle_overhead={idle_ov:+.2f}% [{idle_lo:+.2f}%, {idle_hi:+.2f}%] ({idle_v}) "
        f"post_trace_overhead={post_ov:+.2f}% [{post_lo:+.2f}%, {post_hi:+.2f}%] ({post_v}) "
        f"threshold={threshold:.1f}% verdict={overall}",
        flush=True,
    )
    return {
        "scenario": "idle_and_dormant_overhead",
        "description": "Idle SDK and post-trace dormant overhead vs no-SDK",
        "repeats": args.repeats,
        "threshold_pct": threshold,
        "no_sdk_med_ms": statistics.median(no_sdk_ms),
        "sdk_idle": {
            "med_ms": statistics.median(sdk_idle_ms),
            "overhead_pct": idle_ov,
            "ci95_low_pct": idle_lo,
            "ci95_high_pct": idle_hi,
            "verdict": idle_v,
        },
        "post_trace": {
            "med_ms": statistics.median(post_trace_ms),
            "overhead_pct": post_ov,
            "ci95_low_pct": post_lo,
            "ci95_high_pct": post_hi,
            "verdict": post_v,
        },
        "verdict": overall,
    }


def run_annotation_overhead(ctx: Mapping[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Cost of TraceAnnotation and StepTraceAnnotation."""
    print("\n===== Annotation overhead =====", flush=True)
    max_tokens = args.max_new_tokens
    traced_no_annot_ms: list[float] = []
    traced_annot_ms: list[float] = []
    untraced_annot_ms: list[float] = []
    for rep in range(args.repeats):
        print(
            f"[annotation_overhead] round {rep + 1}/{args.repeats}: traced_no_annot, traced_annot, untraced_annot",
            flush=True,
        )
        res_no = _execute_worker(
            ctx,
            args,
            scenario_name="annotation_overhead",
            label=f"rep{rep}_traced_no_annot",
            logdir=ctx["work"] / "jax_scenarios" / "annotation_overhead" / f"rep{rep}_traced_no_annot_trace",
            prompt_len=args.prompt_len,
            max_new_tokens=max_tokens,
            trace_enabled=True,
            annotate=False,
            perfetto=True,
        )
        res_yes = _execute_worker(
            ctx,
            args,
            scenario_name="annotation_overhead",
            label=f"rep{rep}_traced_annot",
            logdir=ctx["work"] / "jax_scenarios" / "annotation_overhead" / f"rep{rep}_traced_annot_trace",
            prompt_len=args.prompt_len,
            max_new_tokens=max_tokens,
            trace_enabled=True,
            annotate=True,
            perfetto=True,
        )
        res_untraced = _execute_worker(
            ctx,
            args,
            scenario_name="annotation_overhead",
            label=f"rep{rep}_untraced_annot",
            logdir=ctx["work"] / "jax_scenarios" / "annotation_overhead" / f"rep{rep}_untraced_annot_trace",
            prompt_len=args.prompt_len,
            max_new_tokens=max_tokens,
            trace_enabled=False,
            annotate=True,
            perfetto=False,
        )
        traced_no_annot_ms.append(statistics.median(_steady_step_times(res_no["decode_step_ms"], args.drop_steps)))
        traced_annot_ms.append(statistics.median(_steady_step_times(res_yes["decode_step_ms"], args.drop_steps)))
        untraced_annot_ms.append(statistics.median(_steady_step_times(res_untraced["decode_step_ms"], args.drop_steps)))

    threshold = ANNOTATION_THRESHOLD_PCT
    ov_pct, ci_lo, ci_hi = bootstrap_overhead_ci(traced_no_annot_ms, traced_annot_ms)
    verdict = overhead_verdict(ov_pct, ci_lo, ci_hi, threshold)
    print(
        f"annotation_overhead traced_no_annot_med_ms={statistics.median(traced_no_annot_ms):.3f} "
        f"traced_annot_med_ms={statistics.median(traced_annot_ms):.3f} "
        f"untraced_annot_med_ms={statistics.median(untraced_annot_ms):.3f} "
        f"annotation_overhead={ov_pct:+.2f}% ci95=[{ci_lo:+.2f}%, {ci_hi:+.2f}%] "
        f"threshold={threshold:.1f}% verdict={verdict}",
        flush=True,
    )
    return {
        "scenario": "annotation_overhead",
        "description": "Cost of TraceAnnotation and StepTraceAnnotation",
        "repeats": args.repeats,
        "threshold_pct": threshold,
        "traced_no_annot_med_ms": statistics.median(traced_no_annot_ms),
        "traced_annot_med_ms": statistics.median(traced_annot_ms),
        "untraced_annot_med_ms": statistics.median(untraced_annot_ms),
        "overhead_pct": ov_pct,
        "ci95_low_pct": ci_lo,
        "ci95_high_pct": ci_hi,
        "verdict": verdict,
    }


SCENARIO_RUNNERS = {
    "decode_steady_state": run_decode_steady_state,
    "prefill_length_sweep": run_prefill_length_sweep,
    "trace_start_stop_cost": run_trace_start_stop_cost,
    "idle_and_dormant_overhead": run_idle_and_dormant_overhead,
    "annotation_overhead": run_annotation_overhead,
}


def run_scenarios(args: argparse.Namespace) -> int:
    ctx = _prepare_scenario_context(args)
    selected = list(SCENARIO_RUNNERS) if args.scenario == "all" else [args.scenario]
    reports: list[dict[str, Any]] = []
    for name in selected:
        reports.append(SCENARIO_RUNNERS[name](ctx, args))

    out_path = ctx["work"] / "jax_overhead_scenarios.json"
    out_path.write_text(json.dumps({"scenarios": reports}, indent=2), encoding="utf-8")
    print(f"\nrecord overhead_report={out_path}", flush=True)
    failed = [r["scenario"] for r in reports if r.get("verdict") == "FAIL"]
    if failed:
        print(f"RESULT: FAIL {CASE} scenarios failed={','.join(failed)}", flush=True)
        return EXIT_FAIL
    overall = worst_verdict([r["verdict"] for r in reports])
    print(f"RESULT: {overall} {CASE} scenarios={','.join(selected)}", flush=True)
    return EXIT_PASS


# --------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------


def _expect(exc_type, func, text: str) -> None:
    try:
        func()
    except exc_type as exc:
        if text not in str(exc):
            raise AssertionError(f"expected {text!r} in {exc}") from exc
        return
    raise AssertionError(f"expected {exc_type.__name__} containing {text!r}")


def _gguf_write(path: Path, metadata: Sequence[tuple[str, str, Any]], tensors: Sequence[tuple[Any, ...]]) -> None:
    """Write a GGUF v3 file. Kinds: str, u32, f32, strs.

    A tensor is ``(name, dims)`` (type F32, no data) or ``(name, dims, ggml_type, payload)``.
    Data is aligned to 32 bytes, as the default ``general.alignment``.
    """

    def string(value: str) -> bytes:
        data = value.encode("utf-8")
        return struct.pack("<Q", len(data)) + data

    blob = bytearray(b"GGUF")
    blob += struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, kind, value in metadata:
        blob += string(key)
        if kind == "str":
            blob += struct.pack("<I", GGUF_STRING) + string(value)
        elif kind == "u32":
            blob += struct.pack("<II", 4, value)
        elif kind == "f32":
            blob += struct.pack("<If", 6, value)
        elif kind == "strs":
            blob += struct.pack("<IIQ", GGUF_ARRAY, GGUF_STRING, len(value))
            for item in value:
                blob += string(item)
        else:
            raise AssertionError(kind)
    data = bytearray()
    for entry in tensors:
        name, dims = entry[0], entry[1]
        ggml_type = entry[2] if len(entry) > 2 else 0
        blob += string(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        blob += struct.pack("<IQ", ggml_type, len(data))
        data += entry[3] if len(entry) > 3 else b""
        data += b"\0" * (-len(data) % 32)
    blob += b"\0" * (-len(blob) % 32)
    path.write_bytes(bytes(blob) + bytes(data))


def _chrome_events(
    kernels: int = 4,
    details: bool = True,
    dur: float = 5.0,
    gpu: bool = True,
    decode_spans: int = 3,
    decode_kernels: int = 2,
    geometry: str = "regs:32 grid:128,1,1 block:256,1,1",
    names: Sequence[str] = ("wave_reduce", "Cijk_Alik_Bljk_gemm"),
    offset: float = 0.0,
    spacing: float = 4.0,
) -> list[dict[str, Any]]:
    """A host prefill span with ``kernels`` GPU kernels, then ``decode_spans`` steps of ``decode_kernels`` each."""
    events: list[dict[str, Any]] = [
        {"ph": "M", "name": "process_name", "pid": 1, "args": {"name": "/host:CPU"}},
        {"ph": "X", "pid": 1, "tid": 1, "ts": 0, "dur": 90, "name": ANNOT_PREFILL},
    ]
    for step in range(decode_spans):
        events.append({"ph": "X", "pid": 1, "tid": 1, "ts": 100 + 10 * step, "dur": 9, "name": ANNOT_DECODE})
    if gpu:
        events.append({"ph": "M", "name": "process_name", "pid": 2, "args": {"name": "/device:GPU:0"}})
        events.append({"ph": "M", "name": "thread_name", "pid": 2, "tid": 7, "args": {"name": "Stream #7(Compute)"}})
    starts = [10 * index for index in range(kernels)]
    for step in range(decode_spans):
        starts += [100 + 10 * step + spacing * k for k in range(decode_kernels)]
    for index, start in enumerate(starts):
        args = {KERNEL_KEY: geometry} if details else {"bytes": 8}
        events.append(
            {
                "ph": "X",
                "pid": 2,
                "tid": 7,
                "ts": start + offset,
                "dur": dur if dur else 0.0,
                "name": names[index % len(names)],
                "args": args,
            }
        )
    events.append({"ph": "X", "pid": 2, "tid": 8, "ts": 0, "dur": 3, "name": "memcpy", "args": {"bytes": 8}})
    return events


def _write_trace(
    root: Path, events: Sequence[Mapping[str, Any]], xplane: bytes = b"..\x00/device:GPU:0..", perfetto: bool = True
) -> None:
    run = root / "plugins" / "profile" / "2026_01_01_00_00_00"
    run.mkdir(parents=True, exist_ok=True)
    (run / "host.xplane.pb").write_bytes(xplane)
    payload = json.dumps({"traceEvents": list(events)}).encode("utf-8")
    with gzip.open(run / "host.trace.json.gz", "wb") as handle:
        handle.write(payload)
    if perfetto:
        with gzip.open(run / "perfetto_trace.json.gz", "wb") as handle:
            handle.write(payload)


def _safetensors_write(path: Path, tensors: Mapping[str, tuple[str, Any]]) -> None:
    """tensors: name -> (F32|F16|BF16, numpy array). Values must be exact in the chosen dtype."""
    import numpy as np

    header: dict[str, Any] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, (dtype, array) in tensors.items():
        flat = np.ascontiguousarray(array, dtype="<f4")
        if dtype == "F32":
            data = flat.tobytes()
        elif dtype == "F16":
            data = flat.astype("<f2").tobytes()
        elif dtype == "BF16":
            data = (flat.view("<u4") >> 16).astype("<u2").tobytes()
        else:
            raise AssertionError(dtype)
        header[name] = {"dtype": dtype, "shape": list(flat.shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def _weights_self_test(root: Path) -> None:  # noqa: C901
    """Real-weight loading on a tiny model: HF safetensors and GGUF must give the same parameters."""
    try:
        import numpy as np
    except ImportError:
        print("self-test weights=skipped (numpy is not installed)")
        return
    ns = weights_ns()
    dequantize = ns["dequantize"]

    # --- dequantizer layouts, by hand ---------------------------------------
    f16 = lambda value: np.array([value], np.float16).tobytes()  # noqa: E731
    q4_0 = f16(1.0) + bytes([0x9A]) * 16
    if not np.array_equal(dequantize(np.frombuffer(q4_0, np.uint8), 2, 32), [2] * 16 + [1] * 16):
        raise AssertionError("Q4_0 layout")
    q4_k = f16(1.0) + f16(0.0) + bytes([1] * 4 + [0] * 4 + [1] * 4) + bytes([0x21]) * 128
    if not np.array_equal(dequantize(np.frombuffer(q4_k, np.uint8), 12, 256), ([1] * 32 + [2] * 32) * 4):
        raise AssertionError("Q4_K layout")
    q6_k = bytes(128) + bytes(64) + bytes([1] * 16) + f16(1.0)
    if not np.array_equal(dequantize(np.frombuffer(q6_k, np.uint8), 14, 256), [-32] * 256):
        raise AssertionError("Q6_K layout")
    q8_0 = f16(0.5) + np.arange(-16, 16, dtype=np.int8).tobytes()
    if not np.array_equal(dequantize(np.frombuffer(q8_0, np.uint8), 8, 32), np.arange(-16, 16) * 0.5):
        raise AssertionError("Q8_0 layout")

    # --- one tiny model, written as HF safetensors and as GGUF -------------------
    rng = np.random.default_rng(7)

    def tiny(arch: str, bias: bool, tie: bool) -> None:  # noqa: C901
        spec = ModelSpec(
            name="tiny",
            source="test",
            family="qwen2" if arch == "qwen2" else "llama",
            layers=2,
            hidden=64,
            heads=4,
            kv_heads=2,
            head_dim=16,
            ffn=48,
            vocab=1000,
            rope_theta=10000.0,
            rms_eps=1e-6,
            qkv_bias=bias,
            tie_embeddings=tie,
        )
        doc = asdict(spec)
        shapes = ns["expected_shapes"](doc)
        hf_top, hf_layer = ns["HF_TOP"], ns["HF_LAYER"]
        gg_top, gg_layer = ns["GGUF_TOP"], ns["GGUF_LAYER"]
        if hf_layer["wk"].format(i=1) != "model.layers.1.self_attn.k_proj.weight":
            raise AssertionError("hf tensor name")
        if gg_layer["w_down"].format(i=0) != "blk.0.ffn_down.weight":
            raise AssertionError("gguf tensor name")

        def values(shape: tuple[int, ...]) -> Any:
            return rng.integers(-8, 8, size=shape).astype(np.float32) / 4.0  # exact in F32, F16, and BF16

        hf: dict[str, Any] = {hf_top["embed"]: values(shapes["embed"]), hf_top["rms_f"]: values(shapes["rms_f"])}
        gg_values: dict[str, Any] = {gg_top["embed"]: hf[hf_top["embed"]], gg_top["rms_f"]: hf[hf_top["rms_f"]]}
        if not tie:
            hf[hf_top["lm_head"]] = gg_values[gg_top["lm_head"]] = values(shapes["lm_head"])
        permuted = {"wq": spec.heads, "wk": spec.kv_heads, "bq": spec.heads, "bk": spec.kv_heads}
        for i in range(spec.layers):
            for key in ns["layer_keys"](doc):
                array = values(shapes[key])
                if (i, key) == (0, "w_up"):
                    array = rng.integers(-4, 4, size=shapes[key]).astype(np.float32) / 2.0  # exact as Q8_0, scale 0.5
                hf[hf_layer[key].format(i=i)] = array
                exported = array
                if arch == "llama" and key in permuted:  # llama.cpp's convert permutation, written out
                    heads = permuted[key]
                    exported = array.reshape((heads, 2, array.shape[0] // heads // 2, *array.shape[1:]))
                    exported = exported.swapaxes(1, 2).reshape(array.shape)
                gg_values[gg_layer[key].format(i=i)] = exported

        model_dir = root / f"tiny-{arch}-{int(bias)}{int(tie)}"
        model_dir.mkdir()
        kinds = ("F32", "F16", "BF16")
        files = {}
        for index, (name, array) in enumerate(sorted(hf.items())):
            files.setdefault(index % 2, {})[name] = (kinds[index % 3], array)
        _safetensors_write(model_dir / "model-00001.safetensors", files[0])
        _safetensors_write(model_dir / "model-00002.safetensors", files[1])
        weight_map = {name: f"model-0000{1 + index % 2}.safetensors" for index, name in enumerate(sorted(hf))}
        (model_dir / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": weight_map}), encoding="utf-8"
        )
        found = find_safetensors(model_dir)
        if [Path(p).name for p in found] != ["model-00001.safetensors", "model-00002.safetensors"]:
            raise AssertionError(found)

        gguf_path = root / f"tiny-{arch}-{int(bias)}{int(tie)}.gguf"
        entries = []
        for name, array in gg_values.items():
            dims = tuple(reversed(array.shape))
            if name == gg_layer["w_up"].format(i=0):
                q = (array * 2).astype(np.int8).reshape(-1, 32)
                payload = b"".join(f16(0.5) + row.tobytes() for row in q)
                entries.append((name, dims, 8, payload))
            else:
                entries.append((name, dims, 0, np.ascontiguousarray(array, "<f4").tobytes()))
        _gguf_write(gguf_path, [("general.architecture", "str", arch)], entries)

        loaded_hf = ns["load_params"](doc, ns["SafetensorsSource"](found), "hf", np, np.float32)
        weights = plan_gguf_weights(gguf_path, spec)
        source = ns["GgufSource"](weights["path"], weights["tensors"])
        loaded_gg = ns["load_params"](doc, source, "gguf", np, np.float32, permute_qk=(arch == "llama"))
        if weights["arch"] != arch or weights["tensors"][gg_layer["w_up"].format(i=0)]["type"] != 8:
            raise AssertionError(weights["arch"])
        if sorted(loaded_hf["layers"]) != sorted(loaded_gg["layers"]) or ("lm_head" in loaded_hf) == tie:
            raise AssertionError("parameter keys")
        for key, array in loaded_hf["layers"].items():
            if not np.array_equal(array, loaded_gg["layers"][key]):
                raise AssertionError(f"{arch}: layer parameter {key} differs between HF and GGUF")
        for key in ("embed", "rms_f", "lm_head"):
            if key in loaded_hf and not np.array_equal(loaded_hf[key], loaded_gg[key]):
                raise AssertionError(f"{arch}: {key} differs between HF and GGUF")
        if loaded_hf["layers"]["wq"].shape != (2, 64, 64) or loaded_hf["layers"]["wk"].shape != (2, 64, 32):
            raise AssertionError("linear weights must be (in, out)")
        if bias and loaded_hf["layers"]["bk"].shape != (2, 32):
            raise AssertionError("bias shape")

        # plan_weights: directory, GGUF, tokenizer choice
        plan, tokenizer = plan_weights("auto", "hf_dir", str(model_dir), spec, "")
        if plan["kind"] != "safetensors" or tokenizer != {"kind": "hf", "path": str(model_dir)}:
            raise AssertionError((plan["kind"], tokenizer))
        plan, tokenizer = plan_weights("real", "gguf", str(gguf_path), spec, "other/tokenizer")
        if plan["kind"] != "gguf" or tokenizer != {"kind": "hf", "path": "other/tokenizer", "required": True}:
            raise AssertionError(tokenizer)
        plan, tokenizer = plan_weights("auto", "gguf", str(gguf_path), spec, "")
        if tokenizer["kind"] != "gguf" or "bpe" in tokenizer:
            raise AssertionError(tokenizer)

        # a damaged model is refused before the GPU is touched
        if not tie:
            lacking = dict(hf)
            del lacking[hf_top["lm_head"]]
            _safetensors_write(model_dir / "model-00001.safetensors", {k: ("F32", v) for k, v in lacking.items()})
            (model_dir / "model-00002.safetensors").unlink()
            (model_dir / "model.safetensors.index.json").unlink()
            _expect(PrerequisiteError, lambda: plan_weights("real", "hf_dir", str(model_dir), spec, ""), "lack tensors")

    tiny("llama", False, True)
    tiny("qwen2", True, False)

    # --- GGUF refusals -----------------------------------------------------
    spec = ModelSpec("t", "t", "llama", 1, 32, 2, 2, 16, 32, 64, 1e4, 1e-6, False, True)
    doc = asdict(spec)
    names = ns["required_tensors"](doc, "gguf")
    shapes = ns["expected_shapes"](doc)
    keys = ["embed", "rms_f", *list(ns["layer_keys"](doc))]
    dims_of = {gname: tuple(reversed(shapes[key])) for key, gname in zip(keys, names, strict=False)}
    ok = [(n, d, 0, np.zeros(d, np.float32).tobytes()) for n, d in dims_of.items()]
    meta = [("general.architecture", "str", "llama")]
    good = root / "refusal.gguf"
    _gguf_write(good, meta, ok)
    plan_gguf_weights(good, spec)
    short = root / "short.gguf"
    _gguf_write(short, meta, ok[:-1])
    _expect(PrerequisiteError, lambda: plan_gguf_weights(short, spec), "lacks tensors")
    odd = root / "odd.gguf"
    _gguf_write(odd, meta, [(n, d, 10, b"") if n == "blk.0.ffn_up.weight" else (n, d, 0, b"") for n, d, *_ in ok])
    _expect(PrerequisiteError, lambda: plan_gguf_weights(odd, spec), "Q2_K")
    cut = root / "truncated.gguf"
    cut.write_bytes(good.read_bytes()[:-64])
    _expect(PrerequisiteError, lambda: plan_gguf_weights(cut, spec), "truncated")
    wrong = {"embed": (65, 32)}
    bad_shape = ns["GgufSource"](str(good), plan_gguf_weights(good, spec)["tensors"])
    _expect(
        ValueError, lambda: ns["load_array"](bad_shape, "token_embd.weight", np, np.float32, wrong["embed"]), "expected"
    )

    # --- tokenizer plan from a GGUF vocabulary --------------------------------
    bpe = root / "bpe.gguf"
    _gguf_write(
        bpe,
        [
            ("general.architecture", "str", "llama"),
            ("tokenizer.ggml.model", "str", "gpt2"),
            ("tokenizer.ggml.pre", "str", "qwen2"),
            ("tokenizer.ggml.tokens", "strs", ["a", "b", "ab"]),
            ("tokenizer.ggml.merges", "strs", ["a b"]),
        ],
        [],
    )
    plan = gguf_tokenizer_plan(bpe)
    if plan.get("bpe", {}).get("tokens") != ["a", "b", "ab"] or plan["bpe"]["pre"] != "qwen2":
        raise AssertionError(plan)
    _gguf_write(bpe, [("tokenizer.ggml.model", "str", "llama"), ("tokenizer.ggml.tokens", "strs", ["a"] * 80)], [])
    if "bpe" in gguf_tokenizer_plan(bpe):
        raise AssertionError("only byte-level BPE vocabularies are copied")

    # --- weights and tokenizer choices ----------------------------------------
    spec = load_model_spec("qwen25_7b_q4km")
    if plan_weights("auto", "preset", "qwen25_7b_q4km", spec, "") != ({"kind": "random"}, {"kind": "none"}):
        raise AssertionError("preset auto")
    _expect(PrerequisiteError, lambda: plan_weights("real", "preset", "qwen25_7b_q4km", spec, ""), "preset")
    if plan_weights("random", "gguf", "whatever", spec, "") != ({"kind": "random"}, {"kind": "none"}):
        raise AssertionError("random mode")
    empty = root / "no-weights"
    empty.mkdir()
    if plan_weights("auto", "hf_dir", str(empty), spec, "")[0] != {"kind": "random"}:
        raise AssertionError("hf_dir without weights falls back to random")
    _expect(PrerequisiteError, lambda: plan_weights("real", "hf_dir", str(empty), spec, ""), "no *.safetensors")
    _expect(PrerequisiteError, lambda: plan_weights("sometimes", "preset", "x", spec, ""), "--weights")

    # --- generated text verdicts -----------------------------------------------
    text = 'weights=gguf dtype=bfloat16\ntokenizer=gguf\ngenerated_text="Paris is"\n'
    if check_generated_text(text) != ["generated_text='Paris is'"]:
        raise AssertionError(check_generated_text(text))
    _expect(CheckError, lambda: check_generated_text(text.replace('"Paris is"', '"  "')), "empty")
    _expect(CheckError, lambda: check_generated_text(text.replace('generated_text="Paris is"', "")), "missing")
    if check_generated_text("weights=random dtype=bfloat16\ntokenizer=none\n") != []:
        raise AssertionError("random weights need no text")
    warn = check_generated_text("weights=gguf dtype=bfloat16\ntokenizer=failed transformers: boom\n")
    if len(warn) != 1 or not warn[0].startswith("WARN"):
        raise AssertionError(warn)
    print("self-test weights=pass")


def self_test() -> int:  # noqa: C901
    """Verdicts on synthetic files. No GPU, ROCm, or JAX."""
    # Memory maps of the tiny checkpoints may stay open on a failing path. Windows cannot delete those files.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = Path(tmp)
        (root / "weights").mkdir()
        _weights_self_test(root / "weights")

        # --- trace directory verdicts -------------------------------------
        good = root / "good"
        _write_trace(good, _chrome_events())
        summary_file = root / "kernel_summary.json"
        lines = check_trace_dir(good, True, 3, summary_file)
        for expected in (
            "dispatches=10",
            "unique_kernels=2",
            "gpu_processes=1",
            "gpu_streams=1",
            "xplane_device_gpu=yes",
            "check=pass",
            f"kernel_summary_json={summary_file}",
        ):
            if expected not in lines:
                raise AssertionError((expected, lines))
        if any(line.startswith("WARN") for line in lines):
            raise AssertionError(lines)
        wanted = (
            "phase prefill spans=1 dispatches=4 ",
            "phase decode spans=3 dispatches=6 ",
            "phase outside_spans dispatches=0 ",
            "launch geometry=10/10 distinct_configs=1 max_block_threads=256 max_grid_blocks=128",
            "kernel_category gemm count=5 ",
            "kernel_category reduction count=5 ",
            "top_kernel 1 count=5 total_us=25.0 avg_us=5.00 pct=50.0 Cijk_Alik_Bljk_gemm",
            "device /device:GPU:0 dispatches=10 streams=1 kernel_time_us=50.0 ",
        )
        for prefix in wanted:
            if not any(line.startswith(prefix) for line in lines):
                raise AssertionError((prefix, lines))
        if not any("per_step_min=2 per_step_median=2 per_step_max=2" in line for line in lines):
            raise AssertionError(lines)
        document = json.loads(summary_file.read_text(encoding="utf-8"))
        if document["dispatches"] != 10 or document["warnings"] != [] or document["kernels"][0]["pct"] != 50.0:
            raise AssertionError(document)
        warned = check_trace_dir(good, True, 5)
        if not any(line.startswith("WARN expected 1") for line in warned):
            raise AssertionError(warned)
        enforce_strict(lines)
        _expect(CheckError, lambda: enforce_strict(warned), "--strict-trace")

        # extra validation of the dispatches
        def trace_lines(name: str, events: Sequence[Mapping[str, Any]], steps: int = 3) -> list[str]:
            folder = root / name
            _write_trace(folder, events)
            return check_trace_dir(folder, True, steps)

        def has_warning(lines_: Sequence[str], text: str) -> bool:
            return any(line.startswith("WARN") and text in line for line in lines_)

        if not has_warning(trace_lines("skewed", _chrome_events(offset=1_000_000.0)), "no GPU kernel overlaps"):
            raise AssertionError("clock skew must be reported")
        if not has_warning(trace_lines("hole", _chrome_events(decode_kernels=0, kernels=4)), "contain no GPU kernel"):
            raise AssertionError("decode spans without kernels must be reported")
        uneven = _chrome_events(decode_kernels=5, spacing=1.8, dur=1.5)
        dropped = [110 + 1.8 * k for k in (1, 2, 3)]  # three of the five kernels of the second decode step
        uneven = [
            e
            for e in uneven
            if not (e.get("pid") == 2 and e.get("ph") == "X" and any(abs(e["ts"] - t) < 1e-9 for t in dropped))
        ]
        if not has_warning(trace_lines("uneven", uneven), "kernels per decode step vary"):
            raise AssertionError("uneven decode steps must be reported")
        if not has_warning(trace_lines("no_gemm", _chrome_events(names=("wave_reduce",))), "no GEMM-like kernel"):
            raise AssertionError("missing GEMM must be reported")
        if not has_warning(
            trace_lines("big_block", _chrome_events(geometry="grid:8,1,1 block:2048,1,1")), "threads per block"
        ):
            raise AssertionError("oversize blocks must be reported")
        if not has_warning(trace_lines("no_geometry", _chrome_events(geometry="regs:32")), "no grid and block"):
            raise AssertionError("missing launch geometry must be reported")
        two = _chrome_events()
        two += [dict(e, pid=3) for e in two if e.get("pid") == 2 and e.get("ph") == "X"]
        two.append({"ph": "M", "name": "process_name", "pid": 3, "args": {"name": "/device:GPU:1"}})
        if not has_warning(trace_lines("two_gpus", two), "2 GPUs"):
            raise AssertionError("two GPUs must be reported")
        _expect(CheckError, lambda: trace_lines("few", _chrome_events(kernels=1, decode_kernels=0)), "lost events")
        no_ts = [
            {k: v for k, v in e.items() if k != "ts"} if e.get("pid") == 2 and e.get("dur") == 5.0 else e
            for e in _chrome_events()
        ]
        _expect(CheckError, lambda: trace_lines("no_ts", no_ts), "no valid timestamp")
        nameless = [dict(e, name="") if e.get("pid") == 2 and e.get("dur") == 5.0 else e for e in _chrome_events()]
        _expect(CheckError, lambda: trace_lines("nameless", nameless), "no name")
        for name, expected in (
            ("Cijk_Alik_Bljk_MT64x64", "gemm"),
            ("gemm_fusion_dot_1", "gemm"),
            ("wave_reduce", "reduction"),
            ("loop_dynamic_update_slice_fusion", "data_movement"),
            ("loop_add_fusion", "elementwise"),
            ("flash_attention_fwd", "attention"),
            ("mystery", "other"),
        ):
            if kernel_category(name) != expected:
                raise AssertionError((name, kernel_category(name)))

        no_perfetto = root / "no_perfetto"
        _write_trace(no_perfetto, _chrome_events(), perfetto=False)
        check_trace_dir(no_perfetto, False, 3)
        _expect(CheckError, lambda: check_trace_dir(no_perfetto, True, 3), "no perfetto file")

        _expect(CheckError, lambda: check_trace_dir(root / "missing", True, 3), "does not exist")
        empty_dir = root / "empty"
        empty_dir.mkdir()
        _expect(CheckError, lambda: check_trace_dir(empty_dir, False, 3), "no xplane file")

        empty_file = root / "empty_file"
        _write_trace(empty_file, _chrome_events(), xplane=b"")
        _expect(CheckError, lambda: check_trace_dir(empty_file, True, 3), "is empty")

        no_plane = root / "no_plane"
        _write_trace(no_plane, _chrome_events(), xplane=b"/host:CPU only")
        _expect(CheckError, lambda: check_trace_dir(no_plane, True, 3), "plane")

        cpu_only = root / "cpu_only"
        _write_trace(cpu_only, _chrome_events(gpu=False, kernels=0))
        _expect(CheckError, lambda: check_trace_dir(cpu_only, True, 3), "no /device:GPU process")

        no_details = root / "no_details"
        _write_trace(no_details, _chrome_events(details=False))
        _expect(CheckError, lambda: check_trace_dir(no_details, True, 3), "none carry kernel_details")

        zero_dur = root / "zero_dur"
        _write_trace(zero_dur, _chrome_events(dur=0.0))
        _expect(CheckError, lambda: check_trace_dir(zero_dur, True, 3), "none carry kernel_details")

        no_kernels = root / "no_kernels"
        _write_trace(no_kernels, [e for e in _chrome_events(kernels=0, decode_kernels=0) if e.get("name") != "memcpy"])
        _expect(CheckError, lambda: check_trace_dir(no_kernels, True, 3), "no kernel dispatches")

        corrupt = root / "corrupt"
        _write_trace(corrupt, _chrome_events())
        for path in corrupt.rglob("host.trace.json.gz"):
            path.write_bytes(b"not gzip")
        _expect(CheckError, lambda: check_trace_dir(corrupt, True, 3), "not a readable")

        # --- backend and worker output verdicts ---------------------------
        maps = (
            "7f00-7f01 r-xp 00000000 08:01 1 /opt/rocm/lib/librocprofiler-sdk.so.1.0.0\n"
            "7f02-7f03 r-xp 00000000 08:01 2 /opt/rocm/lib/librocprofiler-sdk-roctx.so.1\n"
            "7f04-7f05 r-xp 00000000 08:01 3 /opt/rocm/lib/libroctracer64.so.4\n"
            "7f06-7f07 r-xp 00000000 08:01 4 /opt/rocm/lib/libamdhip64.so.7\n"
            "7f08-7f09 r-xp 00000000 00:00 0\n"
        )
        namespace: dict[str, Any] = {}
        exec(MAPS_HELPER_SRC, namespace)
        found = namespace["rocm_profiler_libs"](maps)
        if found != ["/opt/rocm/lib/librocprofiler-sdk.so.1.0.0", "/opt/rocm/lib/libroctracer64.so.4"]:
            raise AssertionError(found)
        if namespace["rocm_profiler_libs"]("7f00-7f01 r-xp 0 08:01 1 /usr/lib/libcupti.so.12\n"):
            raise AssertionError("non-ROCm library matched")

        sdk_out = "rocm_profiler_libs=/opt/rocm/lib/librocprofiler-sdk.so.1.0.0\n"
        if check_backend(sdk_out)[0] != "backend=rocprofiler-sdk":
            raise AssertionError(check_backend(sdk_out))
        both_out = "rocm_profiler_libs=/a/librocprofiler-sdk.so.1;/a/libroctracer64.so.4\n"
        if check_backend(both_out)[0] != "backend=rocprofiler-sdk+roctracer":
            raise AssertionError(check_backend(both_out))
        _expect(CheckError, lambda: check_backend("rocm_profiler_libs=\n"), "no ROCm profiling library")
        _expect(CheckError, lambda: check_backend("nothing\n"), "no ROCm profiling library")

        done = "inference_done tokens=5,6,7\n"
        if check_inference_done(done) != "5,6,7":
            raise AssertionError("tokens")
        _expect(CheckError, lambda: check_inference_done("inference_done\n"), "missing")
        ok = "tokens_untraced=5,6,7\ntokens_traced=5,6,7\nlogits_finite=yes\n"
        check_tokens(ok, 3)
        _expect(CheckError, lambda: check_tokens(ok, 4), "expected 4 token ids")
        _expect(CheckError, lambda: check_tokens(ok.replace("tokens_traced=5,6,7", "tokens_traced=5,6,8"), 3), "differ")
        _expect(CheckError, lambda: check_tokens(ok.replace("yes", "no"), 3), "not finite")
        _expect(CheckError, lambda: check_tokens("logits_finite=yes\n", 3), "both token lists")

        # --- model specs ---------------------------------------------------
        qwen = spec_from_preset("qwen25_7b_q4km")
        if qwen.param_count() != 7_615_616_512 or qwen.quant != "Q4_K_M":
            raise AssertionError((qwen.param_count(), qwen.quant))
        if spec_from_preset("mistral-7b").param_count() != 7_241_732_096:
            raise AssertionError("mistral")
        if spec_from_preset("llama2-7b").param_count() != 6_738_415_616:
            raise AssertionError("llama2")
        if check_param_range(qwen, 4.0, 8.0) != 7_615_616_512:
            raise AssertionError("range")
        _expect(PrerequisiteError, lambda: check_param_range(qwen, 4.0, 7.0), "7.62B parameters")
        small = spec_from_hf_config(
            {
                "model_type": "qwen2",
                "hidden_size": 1536,
                "num_hidden_layers": 28,
                "num_attention_heads": 12,
                "num_key_value_heads": 2,
                "intermediate_size": 8960,
                "vocab_size": 151936,
                "tie_word_embeddings": True,
            },
            "tiny",
            "test",
        )
        _expect(PrerequisiteError, lambda: check_param_range(small, 4.0, 8.0), "parameters")

        hf = spec_from_hf_config(
            {
                "model_type": "mistral",
                "hidden_size": 4096,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "intermediate_size": 14336,
                "vocab_size": 32000,
            },
            "m",
            "test",
        )
        if hf.param_count() != 7_241_732_096 or hf.qkv_bias or hf.head_dim != 128:
            raise AssertionError(hf)
        _expect(PrerequisiteError, lambda: spec_from_hf_config({"model_type": "mixtral"}, "x", "t"), "not supported")
        _expect(PrerequisiteError, lambda: spec_from_hf_config({"model_type": "llama"}, "x", "t"), "has no hidden_size")

        # --- GGUF header ---------------------------------------------------
        base_meta = [
            ("general.architecture", "str", "qwen2"),
            ("general.name", "str", "Qwen2.5 7B Instruct"),
            ("general.file_type", "u32", 15),
            ("qwen2.block_count", "u32", 28),
            ("qwen2.embedding_length", "u32", 3584),
            ("qwen2.feed_forward_length", "u32", 18944),
            ("qwen2.attention.head_count", "u32", 28),
            ("qwen2.attention.head_count_kv", "u32", 4),
            ("qwen2.attention.layer_norm_rms_epsilon", "f32", 1e-6),
            ("qwen2.rope.freq_base", "f32", 1_000_000.0),
            ("tokenizer.ggml.tokens", "strs", [f"t{i}" for i in range(1200)]),
        ]
        gguf = root / "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
        _gguf_write(
            gguf,
            base_meta,
            [
                ("token_embd.weight", (3584, 1200)),
                ("blk.0.attn_q.bias", (3584,)),
                ("output.weight", (3584, 1200)),
            ],
        )
        parsed = spec_from_gguf(gguf)
        expected = dict(
            layers=28,
            hidden=3584,
            heads=28,
            kv_heads=4,
            head_dim=128,
            ffn=18944,
            vocab=1200,
            qkv_bias=True,
            tie_embeddings=False,
            quant="Q4_K_M",
            family="qwen2",
        )
        for key, value in expected.items():
            if getattr(parsed, key) != value:
                raise AssertionError((key, getattr(parsed, key), value))
        if abs(parsed.rope_theta - 1e6) > 1 or abs(parsed.rms_eps - 1e-6) > 1e-9:
            raise AssertionError(parsed)
        kind, location = classify_model(str(gguf))
        if kind != "gguf" or not location.endswith("Q4_K_M.gguf"):
            raise AssertionError((kind, location))
        if load_model_spec(str(gguf)).layers != 28:
            raise AssertionError("load_model_spec gguf")

        tied = root / "tied.gguf"
        _gguf_write(tied, base_meta, [("token_embd.weight", (3584, 1200))])
        tied_spec = spec_from_gguf(tied)
        if not tied_spec.tie_embeddings or tied_spec.qkv_bias:
            raise AssertionError(tied_spec)

        other = root / "other.gguf"
        _gguf_write(other, [("general.architecture", "str", "gemma2")], [])
        _expect(PrerequisiteError, lambda: spec_from_gguf(other), "not supported")
        bad_magic = root / "bad.gguf"
        bad_magic.write_bytes(b"NOPE" + b"0" * 32)
        _expect(PrerequisiteError, lambda: classify_model(str(bad_magic)), "not a GGUF")
        empty_gguf = root / "empty.gguf"
        empty_gguf.write_bytes(b"")
        _expect(PrerequisiteError, lambda: classify_model(str(empty_gguf)), "empty")
        cut = root / "cut.gguf"
        cut.write_bytes(gguf.read_bytes()[:60])
        _expect(PrerequisiteError, lambda: spec_from_gguf(cut), "cannot read GGUF header")
        _expect(PrerequisiteError, lambda: classify_model(str(root / "missing.gguf")), "does not exist")

        # --- directories, presets, ids -------------------------------------
        folder = root / "local-model"
        folder.mkdir()
        _expect(PrerequisiteError, lambda: classify_model(str(folder)), "config.json")
        (folder / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen2",
                    "hidden_size": 3584,
                    "num_hidden_layers": 28,
                    "num_attention_heads": 28,
                    "num_key_value_heads": 4,
                    "intermediate_size": 18944,
                    "vocab_size": 152064,
                    "rope_theta": 1000000.0,
                    "rms_norm_eps": 1e-6,
                    "tie_word_embeddings": False,
                }
            ),
            encoding="utf-8",
        )
        if classify_model(str(folder))[0] != "hf_dir":
            raise AssertionError("hf_dir")
        if load_model_spec(str(folder)).param_count() != 7_615_616_512:
            raise AssertionError("hf_dir params")
        if classify_model("Qwen/Qwen2.5-7B-Instruct") != ("hf_id", "Qwen/Qwen2.5-7B-Instruct"):
            raise AssertionError("hf_id")
        if classify_model("QWEN25_7B_Q4KM") != ("preset", "qwen25_7b_q4km"):
            raise AssertionError("preset")
        _expect(PrerequisiteError, lambda: classify_model("  "), "empty")

        # --- worker program ------------------------------------------------
        source = worker_source(root / "spec.json")
        compile(source, "<worker>", "exec")
        for token in ("jax.profiler.start_trace", "jax.profiler.stop_trace", "rocm_profiler_libs", "block_until_ready"):
            if token not in source:
                raise AssertionError(token)

        # --- environment ---------------------------------------------------
        saved = {
            k: os.environ.get(k) for k in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "LD_PRELOAD", "JAX_PLATFORMS")
        }
        os.environ.update(HIP_VISIBLE_DEVICES="0", CUDA_VISIBLE_DEVICES="0", LD_PRELOAD="x.so", JAX_PLATFORMS="cpu")
        try:
            env = build_env(Path("/opt/rocm"), "3")
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        for name in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES", "LD_PRELOAD", "JAX_PLATFORMS"):
            if name in env:
                raise AssertionError(f"{name} was not cleared")
        if env["ROCR_VISIBLE_DEVICES"] != "3":
            raise AssertionError(env["ROCR_VISIBLE_DEVICES"])

        rocm_root = root / "rocm"
        (rocm_root / "lib").mkdir(parents=True)
        if find_profiler_libs(rocm_root):
            raise AssertionError("no libraries expected")
        (rocm_root / "lib" / "librocprofiler-sdk.so.1.0.0").write_bytes(b"x")
        (rocm_root / "lib" / "libroctracer64.so.4").write_bytes(b"x")
        if len(find_profiler_libs(rocm_root)) != 2:
            raise AssertionError(find_profiler_libs(rocm_root))

        # --- clean ----------------------------------------------------------
        work = root / "clean-work"
        trace = work / "jax_trace" / "plugins" / "profile" / "run"
        trace.mkdir(parents=True)
        (trace / "host.trace.json.gz").write_bytes(b"x")
        for name in ("jax_infer_worker.py", "jax_infer_spec.json", "jax_kernel_summary.json"):
            (work / name).write_text("x", encoding="utf-8")
        kept = [work / "model.gguf", work / "notes" / "readme.txt"]
        kept[1].parent.mkdir()
        for path in kept:
            path.write_bytes(b"keep")
        outside = root / "outside.txt"
        outside.write_text("keep", encoding="utf-8")
        link = work / "jax_trace_link"
        # A name this script does not own must survive even when it is a link.
        try:
            link.symlink_to(outside, target_is_directory=False)
        except OSError:
            link = None
        if clean_logs(work) != EXIT_PASS:
            raise AssertionError("clean should pass")
        for name in ("jax_trace", "jax_infer_worker.py", "jax_infer_spec.json", "jax_kernel_summary.json"):
            if (work / name).exists():
                raise AssertionError(f"clean left {name}")
        for path in [*kept, outside]:
            if not path.is_file() or path.read_bytes() != b"keep":
                raise AssertionError(f"clean touched {path}")
        if link is not None and not link.is_symlink():
            raise AssertionError("clean removed a path it does not own")
        outside_dir = root / "outside-trace"
        outside_dir.mkdir()
        (outside_dir / "keep.txt").write_bytes(b"keep")
        owned_link = work / "jax_trace"
        try:
            owned_link.symlink_to(outside_dir, target_is_directory=True)
        except OSError:
            owned_link = None
        if owned_link is not None:
            if clean_logs(work) != EXIT_PASS:
                raise AssertionError("clean of a linked jax_trace should pass")
            if owned_link.exists() or owned_link.is_symlink():
                raise AssertionError("clean left the jax_trace link")
            if not (outside_dir / "keep.txt").is_file():
                raise AssertionError("clean followed the jax_trace link and deleted its target")
        if clean_logs(work) != EXIT_PASS:
            raise AssertionError("a second clean should pass")
        if clean_logs(root / "no-such-work") != EXIT_PASS:
            raise AssertionError("clean of a missing directory should pass")
        not_dir = root / "not-a-dir"
        not_dir.write_text("x", encoding="utf-8")
        _expect(PrerequisiteError, lambda: clean_logs(not_dir), "not a directory")

    # Overhead test helper checks.
    ov, lo, hi = bootstrap_overhead_ci([10.0, 10.1, 9.9, 10.0, 10.0], [10.2, 10.3, 10.1, 10.2, 10.2])
    if not (1.0 <= ov <= 3.0 and lo <= ov <= hi):
        raise AssertionError(f"unexpected bootstrap_overhead_ci result: {(ov, lo, hi)}")
    if overhead_verdict(ov, lo, hi, 5.0) != "PASS":
        raise AssertionError("expected PASS when upper CI <= threshold")
    if overhead_verdict(ov, lo, hi, 0.5) != "FAIL":
        raise AssertionError("expected FAIL when lower CI > threshold")
    if overhead_verdict(2.0, 1.0, 6.0, 5.0) != "INCONCLUSIVE":
        raise AssertionError("expected INCONCLUSIVE when CI straddles threshold")
    # Decode limits: both the percentage and the us/dispatch limit have to hold.
    for expected, values in (
        (("PASS", "PASS"), (15.297, 7.26, 6.56, 8.10, 752.6)),  # Qwen2.5-7B, MI325X
        (("PASS", "PASS"), (14.479, 9.24, 6.61, 9.71, 825.4)),  # Llama 3.1 8B, MI325X
        (("FAIL", "PASS"), (15.0, 22.0, 21.0, 23.0, 2000.0)),
        (("PASS", "FAIL"), (15.0, 7.0, 6.5, 7.5, 300.0)),
        (("INCONCLUSIVE", "PASS"), (15.0, 14.0, 13.0, 16.0, 2000.0)),
    ):
        if decode_verdicts(*values)[:2] != expected:
            raise AssertionError(f"decode_verdicts{values} should be {expected}, got {decode_verdicts(*values)}")
    if abs(decode_verdicts(15.297, 7.26, 6.56, 8.10, 752.6)[2][0] - 1.48) > 0.01:
        raise AssertionError("unexpected us/dispatch conversion")
    _expect(CheckError, lambda: decode_verdicts(15.0, 7.0, 6.0, 8.0, 0.0), "no kernel dispatches")
    if [worst_verdict(v) for v in (("PASS", "FAIL"), ("INCONCLUSIVE", "PASS"), ("PASS", "PASS"))] != [
        "FAIL",
        "INCONCLUSIVE",
        "PASS",
    ]:
        raise AssertionError("unexpected worst_verdict result")
    if _steady_step_times([5.0, 4.0, 3.0, 2.0, 1.0], 2) != [3.0, 2.0, 1.0]:
        raise AssertionError("unexpected _steady_step_times result")
    if _steady_step_times([5.0], 3) != [5.0]:
        raise AssertionError("_steady_step_times should keep at least one sample")
    if _parse_float_list("1.5, 2.5, 3.0") != [1.5, 2.5, 3.0]:
        raise AssertionError("unexpected _parse_float_list result")
    if _parse_int_csv("512,2048,8192", "--prefill-lens") != [512, 2048, 8192]:
        raise AssertionError("unexpected _parse_int_csv result")
    parsed = build_parser().parse_args(["--scenario", "decode_steady_state", "--repeats", "3", "--drop-steps", "2"])
    if parsed.scenario != "decode_steady_state" or parsed.repeats != 3 or parsed.drop_steps != 2:
        raise AssertionError("unexpected scenario CLI parse result")

    print("self-test=pass")
    return EXIT_PASS


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"{CASE}: jax.profiler trace of a 4-7B parameter LLM inference on one ROCm GPU.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        default="",
        help=(
            "GGUF file, local model directory with config.json, Hugging Face id, or preset "
            f"({', '.join(sorted(PRESET_ALIASES))}). Example: Qwen2.5-7B-Instruct-Q4_K_M.gguf. "
            "GGUF files and model directories supply real weights. A Hugging Face id is downloaded "
            "(safetensors) unless --weights random. Presets have no weights."
        ),
    )
    parser.add_argument(
        "--weights",
        choices=WEIGHT_MODES,
        default="auto",
        help=(
            "real: load the checkpoint, fail if it has no usable weights. random: read only the architecture. "
            "auto: real when the model has weights, else random with a notice"
        ),
    )
    parser.add_argument(
        "--prompt", default="The capital of France is", help="prompt text (real weights with a tokenizer)"
    )
    parser.add_argument(
        "--tokenizer",
        default="",
        help="tokenizer directory or Hugging Face id. Default: the model directory, or the tokenizer inside the GGUF",
    )
    parser.add_argument(
        "--rocm-path",
        default=None,
        help="ROCm prefix with lib/ and bin/rocminfo. Default: ROCM_PATH, /opt/rocm, or pip's _rocm_sdk_core directory",
    )
    parser.add_argument(
        "--gpu",
        default=os.environ.get("ROCR_VISIBLE_DEVICES") or "0",
        help="ROCR_VISIBLE_DEVICES value. Default: the inherited value, else 0",
    )
    parser.add_argument(
        "--prompt-len",
        type=int,
        default=64,
        help="synthetic prompt length in token ids (used only when there is no tokenizer)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=8, help="tokens to generate (>= 2)")
    parser.add_argument(
        "--dtype", choices=("bfloat16", "float16"), default="bfloat16", help="weight and activation dtype"
    )
    parser.add_argument("--seed", type=int, default=0, help="seed for random weights")
    parser.add_argument(
        "--min-params-b", type=float, default=4.0, help="smallest accepted model, in billions of parameters"
    )
    parser.add_argument(
        "--max-params-b", type=float, default=8.0, help="largest accepted model, in billions of parameters"
    )
    parser.add_argument(
        "--strict-trace",
        action="store_true",
        help="fail on any WARN finding of the kernel dispatch report (clock alignment, kernels per step, GEMM, ...)",
    )
    parser.add_argument(
        "--timeout", type=float, default=3600.0, help="seconds before the worker is killed (compile included)"
    )
    parser.add_argument(
        "--work-dir",
        default=str(Path.home() / "jax-rocm-profile"),
        help="directory for the worker, its spec, the jax_trace output, and the kernel summary",
    )
    parser.add_argument("--self-test", action="store_true", help="check verdicts without a GPU and exit")
    parser.add_argument(
        "--clean",
        action="store_true",
        help=(
            "delete the log files this script wrote in --work-dir (jax_trace, jax_infer_worker.py, "
            "jax_infer_spec.json, jax_kernel_summary.json, jax_overhead_scenarios.json, jax_scenarios) "
            "and exit. Other files there are kept"
        ),
    )
    parser.add_argument(
        "--scenario",
        choices=SCENARIO_CHOICES,
        default="default",
        help=(
            "which test to run: default (existing JAX-PROF-01 profiling test), "
            "decode_steady_state (decode A/B), prefill_length_sweep (prefill prompt-length sweep), "
            "trace_start_stop_cost (start/stop & serialization sweep), idle_and_dormant_overhead "
            "(idle SDK & post-trace dormant), annotation_overhead (TraceAnnotation cost), "
            "or all (run the five overhead tests in turn)"
        ),
    )
    parser.add_argument(
        "--repeats", type=int, default=5, help="interleaved repeats per test (all except trace_start_stop_cost)"
    )
    parser.add_argument(
        "--drop-steps", type=int, default=3, help="initial decode steps to drop before computing median"
    )
    parser.add_argument(
        "--prefill-lens",
        default="512,2048,8192",
        help="comma-separated synthetic prompt lengths for prefill_length_sweep",
    )
    parser.add_argument(
        "--sweep-tokens",
        default="8,64,256",
        help="comma-separated --max-new-tokens values for trace_start_stop_cost",
    )
    return parser


# Names this script writes into --work-dir. --clean removes only these.
CLEAN_OUTPUTS = (
    "jax_trace",
    "jax_infer_worker.py",
    "jax_infer_spec.json",
    "jax_kernel_summary.json",
    "jax_overhead_scenarios.json",
    "jax_scenarios",
)


def clean_logs(work_dir: Path) -> int:
    """Delete this script's logs in ``work_dir`` and leave everything else.

    A matching name that is a symlink is unlinked. The directory it points at
    is not removed. A real path that resolves outside ``work_dir`` is refused.
    """
    work_dir = work_dir.expanduser().resolve()
    if not work_dir.exists():
        print(f"clean=nothing {work_dir} does not exist", flush=True)
        return EXIT_PASS
    if not work_dir.is_dir():
        raise PrerequisiteError(f"--work-dir is not a directory: {work_dir}")
    removed = 0
    for name in CLEAN_OUTPUTS:
        path = work_dir / name
        if not path.is_symlink() and not path.exists():
            continue
        if path.parent.resolve() != work_dir:
            raise CheckError(f"FAIL refusing to clean outside the work dir: {path}")
        try:
            if path.is_symlink():
                path.unlink()
            elif not path.resolve().is_relative_to(work_dir):
                raise CheckError(f"FAIL refusing to clean outside the work dir: {path}")
            elif path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        except OSError as exc:
            raise CheckError(f"FAIL could not remove {path}: {exc}") from exc
        print(f"removed {path}", flush=True)
        removed += 1
    print(f"clean=pass removed={removed} from {work_dir}", flush=True)
    return EXIT_PASS


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.self_test:
            return self_test()
        if args.clean:
            return clean_logs(Path(args.work_dir))
        if args.scenario != "default":
            return run_scenarios(args)
        return run_case(args)
    except PrerequisiteError as exc:
        print(f"PREREQUISITE: {exc}", file=sys.stderr)
        return EXIT_PREREQ
    except CheckError as exc:
        print(exc, file=sys.stderr)
        return EXIT_FAIL
    except AssertionError as exc:
        print(f"self-test=fail {exc}", file=sys.stderr)
        return EXIT_FAIL
    except KeyboardInterrupt:
        print("FAIL interrupted", file=sys.stderr)
        return EXIT_INTERRUPT


if __name__ == "__main__":
    sys.exit(main())

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Synthetic model shard layouts (Llama-style, tensor-parallel) for loader use cases.

The file body is the deterministic pattern stream, so tensors need no stored
reference: tensor bytes at file offset X must equal pattern(seed, X).
"""

import json
import os

from . import pattern

DTYPE_BYTES = {"bf16": 2, "fp16": 2, "fp8": 1, "fp32": 4}


def llama_shard_tensors(hidden, inter, layers, tp, vocab=0, kv_div=8, dtype="bf16", first_layer=0):
    """Tensors held by one TP rank, as (name, nbytes)."""
    b = DTYPE_BYTES[dtype]
    out = []
    if vocab:
        out.append(("embed_tokens.weight", vocab * hidden // tp * b))
    for i in range(first_layer, first_layer + layers):
        p = f"layers.{i}."
        out += [
            (p + "input_layernorm.weight", hidden * b),
            (p + "self_attn.q_proj.weight", hidden * hidden // tp * b),
            (p + "self_attn.k_proj.weight", hidden * (hidden // kv_div) // tp * b),
            (p + "self_attn.v_proj.weight", hidden * (hidden // kv_div) // tp * b),
            (p + "self_attn.o_proj.weight", hidden * hidden // tp * b),
            (p + "post_attention_layernorm.weight", hidden * b),
            (p + "mlp.gate_proj.weight", hidden * inter // tp * b),
            (p + "mlp.up_proj.weight", hidden * inter // tp * b),
            (p + "mlp.down_proj.weight", hidden * inter // tp * b),
        ]
    return out


def layout(tensors, kind, header_bytes=None, align=4096):
    """Assign file offsets.

    kind='safetensors': 8-byte length + JSON header, tensors packed back to back
    (the real safetensors format; offsets inherit the header's misalignment).
    kind='aligned': header padded to `align` and every tensor start/size padded to `align`.
    """
    hdr = header_bytes
    if hdr is None:
        hdr = 8 + len(json.dumps({n: {"dtype": "BF16", "shape": [s], "data_offsets": [0, s]} for n, s in tensors}))
    out, off = [], hdr
    if kind == "aligned":
        off = _up(hdr, align)
    for name, size in tensors:
        out.append({"name": name, "offset": off, "size": size})
        off += _up(size, align) if kind == "aligned" else size
    return {"kind": kind, "header_bytes": hdr, "file_size": off, "tensors": out}


def _up(x, a):
    return (x + a - 1) // a * a


def write_shard(path, lay, seed):
    pattern.write_pattern_file(path, lay["file_size"], seed)
    with open(path + ".json", "w") as f:
        json.dump(lay, f)


def ensure_shards(directory, n, tensors, kind, seed_base=1000):
    """Create n shard files (one per rank) if missing; returns [(path, layout, seed)]."""
    os.makedirs(directory, exist_ok=True)
    out = []
    for r in range(n):
        lay = layout(tensors, kind)
        path = os.path.join(directory, f"model-rank{r:02d}-{kind}.bin")
        seed = seed_base + r
        if not (os.path.exists(path) and os.path.getsize(path) == lay["file_size"]):
            write_shard(path, lay, seed)
        out.append((path, lay, seed))
    return out


def alignment_report(lay, align=4096):
    ts = lay["tensors"]
    aligned = [t for t in ts if t["offset"] % align == 0 and t["size"] % align == 0]
    total = sum(t["size"] for t in ts)
    return {
        "tensors": len(ts),
        "aligned_tensors": len(aligned),
        "aligned_bytes_share": sum(t["size"] for t in aligned) / total if total else 0.0,
    }

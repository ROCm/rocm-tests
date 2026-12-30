#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Whether a Hugging Face model is in the local cache, and the tensor-parallel size to serve it with; one JSON line.

  vllm_model.py <model> <max_tp> <gpu_memory_utilization> <gpus> <mem_gb_per_gpu> [forced_tp] [hub_dir] [revision]

cached: the model resolves offline at the revision ('' = as cached) in hub_dir (then "hub" names it, to use as
HF_HUB_CACHE) or in the default cache.
tp: the forced value when given (none when it exceeds the GPUs), else the largest power of two up to min(max_tp, gpus)
that divides the attention heads and is a divisor or multiple of the KV heads; none when the weights do not fit with
room for the KV cache (weights * 1.3 > tp * memory per GPU * utilization). Result: {"cached", "hub", "tp", "info"}.
"""

from __future__ import annotations

import glob
import json
import os
import sys


def resolve(model: str, hub: str, revision: str = "") -> tuple[str, str]:
    """(snapshot directory, hub used: hub_dir or '') or ('', '')."""
    from huggingface_hub import snapshot_download

    os.environ["HF_HUB_OFFLINE"] = "1"
    for h in ([hub] if hub else []) + [""]:
        try:
            kw = {**({"cache_dir": h} if h else {}), **({"revision": revision} if revision else {})}
            return snapshot_download(model, local_files_only=True, **kw), h
        except Exception:  # not cached there (any hub error)
            continue
    return "", ""


def main(argv: list[str]) -> int:
    model, mx, util, ngpu, mem = argv[1], int(argv[2]), float(argv[3]), int(argv[4]), float(argv[5])
    forced = argv[6] if len(argv) > 6 else ""
    hub = argv[7] if len(argv) > 7 else ""
    d, used = resolve(model, hub, argv[8] if len(argv) > 8 else "")
    out: dict = {"cached": bool(d), "hub": used, "tp": None, "info": ""}
    if d:
        with open(os.path.join(d, "config.json")) as f:
            cfg = json.load(f)
        cfg = cfg.get("text_config", cfg)
        heads = cfg.get("num_attention_heads", 1)
        kv = cfg.get("num_key_value_heads", heads)
        gb = sum(os.path.getsize(f) for f in glob.glob(os.path.join(d, "*.safetensors"))) / 2**30

        def ok(tp: int) -> bool:
            return heads % tp == 0 and (kv % tp == 0 or tp % kv == 0)

        if forced:
            tp = int(forced)
            if tp > ngpu:
                out["info"] = f"needs_{tp}_gpus"
                print(json.dumps(out))
                return 0
        else:
            tp = 1
            while tp * 2 <= min(mx, ngpu) and ok(tp * 2):
                tp *= 2
        if gb * 1.3 > tp * mem * util:
            out["info"] = f"model_{gb:.0f}GB_does_not_fit_tp{tp}"
        else:
            out.update(tp=tp, info=f"model_gb={gb:.1f}")
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

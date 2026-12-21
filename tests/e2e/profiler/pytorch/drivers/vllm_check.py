# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""vLLM offline runs for profiler checks.

  python3 vllm_check.py <plain|tprof|cycles> <out_dir> [cycles]
plain: generate only. tprof: one torch.profiler window via llm.start_profile/stop_profile, then count GPU kernel events
in each trace file. cycles: N start/stop windows in a row (hang check), then the trace files they wrote:
"VLLM_CYCLE_TRACES windows=<N> files=<n> with_kernels=<n> gpu_kernels=<n> unreadable=<n>". Prints VLLM_* lines.
The model is read at its pinned revision from the local Hugging Face cache only (the caller sets HF_HUB_OFFLINE=1).
"""

import glob
import gzip
import json
import os
import sys
import time

from vllm import LLM, SamplingParams

# the pin of tests/e2e/profiler/_hf.py (this script runs on the node without the area's modules)
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def traces(out, quiet=False):
    """GPU kernel events of every trace file under out (None for an unreadable file); one VLLM_TRACE line per file
    unless quiet."""
    res = []
    for f in sorted(glob.glob(os.path.join(out, "**", "*.json*"), recursive=True)):
        op = gzip.open if f.endswith(".gz") else open
        try:
            with op(f, "rt") as fh:
                ev = json.load(fh).get("traceEvents", [])
        except Exception as e:
            res.append(None)
            print(f"VLLM_TRACE file={os.path.basename(f)} unreadable={e}", flush=True)
            continue
        kern = sum(1 for e in ev if e.get("cat") == "kernel")
        res.append(kern)
        if not quiet:
            pids = sorted({e.get("pid") for e in ev if e.get("cat") in ("cpu_op", "kernel")}, key=str)[:4]
            print(f"VLLM_TRACE file={os.path.basename(f)} events={len(ev)} gpu_kernels={kern} pids={pids}", flush=True)
    return res


def main():
    mode, out = sys.argv[1], sys.argv[2]
    cycles = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    os.makedirs(out, exist_ok=True)
    kw = dict(
        model=MODEL,
        revision=REVISION,
        tokenizer_revision=REVISION,
        gpu_memory_utilization=0.3,
        max_model_len=2048,
        seed=0,
    )
    if mode in ("tprof", "cycles"):
        kw["profiler_config"] = {"profiler": "torch", "torch_profiler_dir": out}
    t0 = time.time()
    llm = LLM(**kw)
    print(f"VLLM_READY s={time.time() - t0:.1f}", flush=True)
    prompts = ["The capital of France is"] * 16
    sp = SamplingParams(max_tokens=64, temperature=0)
    llm.generate(prompts, sp)
    if mode == "plain":
        t = time.time()
        res = llm.generate(prompts, sp)
        print(f"VLLM_GEN s={time.time() - t:.3f} tokens={sum(len(r.outputs[0].token_ids) for r in res)}", flush=True)
    elif mode == "tprof":
        llm.start_profile()
        t = time.time()
        res = llm.generate(prompts, sp)
        gen = time.time() - t
        llm.stop_profile()
        print(f"VLLM_GEN s={gen:.3f} tokens={sum(len(r.outputs[0].token_ids) for r in res)}", flush=True)
        time.sleep(2)
        traces(out)
    else:
        for i in range(cycles):
            t = time.time()
            llm.start_profile()
            llm.generate(prompts[:4], SamplingParams(max_tokens=16, temperature=0))
            llm.stop_profile()
            print(f"VLLM_CYCLE {i} s={time.time() - t:.2f}", flush=True)
        time.sleep(2)
        res = traces(out, quiet=True)
        print(
            f"VLLM_CYCLE_TRACES windows={cycles} files={len(res)} with_kernels={sum(1 for k in res if k)} "
            f"gpu_kernels={sum(k or 0 for k in res)} unreadable={sum(1 for k in res if k is None)}",
            flush=True,
        )
    print(f"VLLM_DONE mode={mode} total_s={time.time() - t0:.1f}", flush=True)


if __name__ == "__main__":  # spawned engine workers (VLLM_WORKER_MULTIPROC_METHOD=spawn) re-import this file
    main()

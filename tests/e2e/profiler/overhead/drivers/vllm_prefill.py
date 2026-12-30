# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Prefill of long prompts in vLLM (offline engine): time to first token for 8 distinct prompts of about 8K tokens.

Model: PROFILER_TEST_VLLM_MODEL (default Qwen/Qwen2.5-0.5B-Instruct) at PROFILER_TEST_VLLM_REVISION (the case passes the
pinned revision; unset: as cached), from the local Hugging Face cache only (the case sets HF_HUB_OFFLINE=1), prefix
cache off, one generated token. One untimed prompt first (warm-up). Prints: PREFILL tokens=<prompt tokens> seconds=<time
of the 8 prompts>
"""

import os
import time

from vllm import LLM, SamplingParams

m = os.environ.get("PROFILER_TEST_VLLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
rev = os.environ.get("PROFILER_TEST_VLLM_REVISION") or None
llm = LLM(
    model=m,
    revision=rev,
    tokenizer_revision=rev,
    gpu_memory_utilization=0.4,
    max_model_len=16384,
    seed=0,
    enforce_eager=False,
    enable_prefix_caching=False,
)
p = [f"document {i}: " + " ".join(f"w{i}_{j}" for j in range(2000)) for i in range(9)]
llm.generate(p[8:], SamplingParams(max_tokens=1))
t = time.perf_counter()
out = llm.generate(p[:8], SamplingParams(max_tokens=1))
dt = time.perf_counter() - t
print(f"PREFILL tokens={sum(len(o.prompt_token_ids) for o in out)} seconds={dt:.3f}", flush=True)

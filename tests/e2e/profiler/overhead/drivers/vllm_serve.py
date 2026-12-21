# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""vLLM offline serving throughput: 64 short questions, 128 output tokens each, greedy.

  vllm_serve.py graphs|eager    eager: enforce_eager=True (no HIP graphs)

Model: PROFILER_TEST_VLLM_MODEL (default Qwen/Qwen2.5-0.5B-Instruct) at PROFILER_TEST_VLLM_REVISION (the case passes the
pinned revision; unset: as cached), from the local Hugging Face cache only (the case sets HF_HUB_OFFLINE=1). 4 untimed
requests first (warm-up). Prints: SERVE tokens_per_s=<generated tokens per second>
"""

import os
import sys
import time

from vllm import LLM, SamplingParams

m = os.environ.get("PROFILER_TEST_VLLM_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
rev = os.environ.get("PROFILER_TEST_VLLM_REVISION") or None
llm = LLM(
    model=m,
    revision=rev,
    tokenizer_revision=rev,
    gpu_memory_utilization=0.4,
    max_model_len=2048,
    seed=0,
    enforce_eager=sys.argv[1] == "eager",
)
ps = [f"Question {i}: explain GPU profiling." for i in range(64)]
sp = SamplingParams(max_tokens=128, temperature=0)
llm.generate(ps[:4], sp)
t = time.perf_counter()
out = llm.generate(ps, sp)
dt = time.perf_counter() - t
print(f"SERVE tokens_per_s={sum(len(o.outputs[0].token_ids) for o in out) / dt:.1f}", flush=True)

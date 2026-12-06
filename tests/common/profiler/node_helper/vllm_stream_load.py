# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Streaming load against one vLLM OpenAI server with exact prompt and output lengths.

  vllm_stream_load.py <model> <port> <requests> <concurrency> <in_tokens>[,<in_tokens>...] <out_tokens> [seconds]

Prompts are seeded random token ids (exact length); several input lengths are used round-robin. Outputs run to
out_tokens (ignore_eos). With [seconds], requests keep being issued until that time has passed (requests is then only
the minimum). Prints one line:
LOAD requests=<n> errors=<e> out_tok_per_s=<t> ttft_p50_ms ttft_p99_ms itl_p50_ms itl_p99_ms e2e_p99_ms seconds
     boot_start_ns boot_end_ns (CLOCK_BOOTTIME, the rocprofiler-sdk time stamp clock)
Run with the interpreter that serves vLLM (it has aiohttp); the serving drivers of every sub-area use this one copy.
"""

import asyncio
import itertools
import json
import random
import sys
import time

import aiohttp

model, port, nreq, conc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
ins = [int(x) for x in sys.argv[5].split(",")]
out_tokens = int(sys.argv[6])
seconds = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
rng = random.Random(4321)  # nosec B311 - reproducible prompts, not security


def prompt(i):
    return [rng.randrange(1000, 30000) for _ in range(ins[i % len(ins)])]


def q(v, p):
    return sorted(v)[min(len(v) - 1, int(p * len(v)))] if v else float("nan")


async def main():
    ttft, itl, e2e = [], [], []
    errors = 0
    done = 0
    tokens = 0
    timeout = aiohttp.ClientTimeout(total=1800)
    t0 = time.perf_counter()
    b0 = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    counter = iter(range(10**9))

    async def worker(s):
        nonlocal errors, done, tokens
        while True:
            i = next(counter)
            if i >= nreq and (not seconds or time.perf_counter() - t0 >= seconds):
                return
            body = {
                "model": model,
                "prompt": prompt(i),
                "max_tokens": out_tokens,
                "temperature": 0,
                "ignore_eos": True,
                "stream": True,
            }
            t = time.perf_counter()
            stamps, finish = [], None
            try:
                async with s.post(f"http://127.0.0.1:{port}/v1/completions", json=body) as resp:
                    if resp.status != 200:
                        errors += 1
                        await resp.read()
                        continue
                    async for raw in resp.content:
                        line = raw.decode().strip()
                        if not line.startswith("data:") or line == "data: [DONE]":
                            continue
                        choices = json.loads(line[5:]).get("choices")
                        if choices:
                            stamps.append(time.perf_counter())
                            finish = choices[0].get("finish_reason") or finish
            except Exception:
                errors += 1
                continue
            if not stamps or finish != "length":  # ignore_eos: only max_tokens ends a complete stream
                errors += 1
                continue
            ttft.append(1e3 * (stamps[0] - t))
            itl.extend(1e3 * (b - a) for a, b in itertools.pairwise(stamps))
            e2e.append(1e3 * (stamps[-1] - t))
            tokens += out_tokens
            done += 1

    async with aiohttp.ClientSession(timeout=timeout) as s:
        await asyncio.gather(*(worker(s) for _ in range(conc)))
    dt = time.perf_counter() - t0
    b1 = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    print(
        f"LOAD requests={done} errors={errors} out_tok_per_s={tokens / dt:.1f} ttft_p50_ms={q(ttft, .5):.1f} "
        f"ttft_p99_ms={q(ttft, .99):.1f} itl_p50_ms={q(itl, .5):.2f} itl_p99_ms={q(itl, .99):.2f} "
        f"e2e_p99_ms={q(e2e, .99):.0f} seconds={dt:.1f} boot_start_ns={b0} boot_end_ns={b1}",
        flush=True,
    )


asyncio.run(main())

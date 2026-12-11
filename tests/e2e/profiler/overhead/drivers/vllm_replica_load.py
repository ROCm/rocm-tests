# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Client-side round-robin router over N vLLM OpenAI servers, coding-trace-like load (short outputs).

  vllm_replica_load.py <model> <first_port> <replicas> <requests> <concurrency> [seed]

Prompts are ~500 tokens of seeded random words (seed 1234 unless given); max_tokens is drawn with median 13 (Azure
coding trace). A second round on the same servers needs another seed: vLLM's prefix cache serves repeated prompts.
Prints one line: LOAD requests=<n> errors=<e> req_per_s=<r> p50_ms=<x> p99_ms=<y> replica_p99_ms=<a,b,...>
(requests = sent; errors = non-200, unparsable or not ended by max_tokens).
"""

import asyncio
import json
import math
import random
import sys
import time

import aiohttp

model, port0, reps, nreq, conc = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
rng = random.Random(int(sys.argv[6]) if len(sys.argv) > 6 else 1234)  # nosec B311 - seeded synthetic load
words = [f"w{i}" for i in range(2000)]
jobs = []
for i in range(nreq):
    toks = max(1, min(64, round(math.exp(rng.gauss(math.log(13), 0.6)))))
    jobs.append((i % reps, " ".join(rng.choice(words) for _ in range(500)), toks))


async def main():
    lat = [[] for _ in range(reps)]
    errors = 0
    sem = asyncio.Semaphore(conc)
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout) as s:

        async def one(r, prompt, toks):
            nonlocal errors
            async with sem:
                t = time.perf_counter()
                try:
                    async with s.post(
                        f"http://127.0.0.1:{port0 + r}/v1/completions",
                        json={
                            "model": model,
                            "prompt": prompt,
                            "max_tokens": toks,
                            "temperature": 0,
                            "ignore_eos": True,
                        },
                    ) as resp:
                        body = await resp.text()
                        choices = json.loads(body).get("choices") if resp.status == 200 else None
                        if not choices or choices[0].get("finish_reason") != "length":  # ignore_eos: max_tokens ends it
                            errors += 1
                            return
                except Exception:
                    errors += 1
                    return
                lat[r].append(1e3 * (time.perf_counter() - t))

        t0 = time.perf_counter()
        await asyncio.gather(*(one(*j) for j in jobs))
        dt = time.perf_counter() - t0
    allv = sorted(v for one_lat in lat for v in one_lat)

    def q(v, p):
        return v[min(len(v) - 1, int(p * len(v)))] if v else float("nan")

    print(
        f"LOAD requests={nreq} errors={errors} req_per_s={len(allv) / dt:.2f} p50_ms={q(allv, 0.5):.1f} "
        f"p99_ms={q(allv, 0.99):.1f} replica_p99_ms={','.join(f'{q(sorted(one_lat), 0.99):.0f}' for one_lat in lat)}",
        flush=True,
    )


asyncio.run(main())

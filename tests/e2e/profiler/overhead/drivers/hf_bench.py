# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Fine-tune steps of real Hugging Face models on synthetic tokens.

  hf_bench.py bert    sequence classification, PROFILER_TEST_HF_BERT (default bert-base-uncased), batch 32 x 128
  hf_bench.py llama   causal LM, PROFILER_TEST_HF_LLAMA (default TinyLlama/TinyLlama-1.1B-Chat-v1.0), bf16,
                      batch 4 x 256

The checkpoint is read from the local Hugging Face cache only, at PROFILER_TEST_HF_BERT_REVISION or
PROFILER_TEST_HF_LLAMA_REVISION (the case passes the pinned revision; unset: as cached).

Prints: HF model=<m> name=<checkpoint> samples_per_s=<rate> steps=<n> loss_finite=<True|False> last_loss=<v>
<stepclock fields: timed span, start-up, every timed step (each step reads its loss, so it ends synchronized)>
"""

import math
import os
import sys
import time

import stepclock
import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification

which = sys.argv[1]
torch.manual_seed(0)
if which == "bert":
    name = os.environ.get("PROFILER_TEST_HF_BERT", "bert-base-uncased")
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=2, revision=os.environ.get("PROFILER_TEST_HF_BERT_REVISION") or None, local_files_only=True
    ).cuda()  # nosec B615 - offline, at the case's pinned revision
    batch, seq, warm, steps = 32, 128, 5, 20
    labels = torch.randint(0, 2, (batch,), device="cuda")
else:
    name = os.environ.get("PROFILER_TEST_HF_LLAMA", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    model = AutoModelForCausalLM.from_pretrained(
        name,
        torch_dtype=torch.bfloat16,
        revision=os.environ.get("PROFILER_TEST_HF_LLAMA_REVISION") or None,
        local_files_only=True,
    ).cuda()  # nosec B615 - offline, at the case's pinned revision
    batch, seq, warm, steps = 4, 256, 3, 10
    labels = None
vocab = model.config.vocab_size
opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
ids = torch.randint(0, vocab, (batch, seq), device="cuda")
finite, loss_v = True, float("nan")


def step():
    global finite, loss_v
    opt.zero_grad(set_to_none=True)
    out = model(input_ids=ids, labels=labels if labels is not None else ids)
    out.loss.backward()
    opt.step()
    loss_v = out.loss.item()
    finite = finite and math.isfinite(loss_v)


model.train()
for _ in range(warm):
    step()
torch.cuda.synchronize()
span = stepclock.Span()
span.begin()
t0 = time.perf_counter()
ts = []
for _ in range(steps):
    ts0 = time.perf_counter()
    step()
    ts.append(1e3 * (time.perf_counter() - ts0))
torch.cuda.synchronize()
dt = time.perf_counter() - t0
span.end()
print(
    f"HF model={which} name={name} samples_per_s={steps * batch / dt:.2f} steps={steps} loss_finite={finite} "
    f"last_loss={loss_v:.4f} {stepclock.fields(span, ts)}",
    flush=True,
)

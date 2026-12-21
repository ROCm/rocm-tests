# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Decoder training step workload (8 transformer layers, d_model 1024, AdamW, bf16 autocast) with a result check.

  python3 transformer_train.py --warmup 5 --iters 30 --json-out <file>

Every step's loss is kept; the run is correct when every loss is finite. Prints "RESULT: <file> correct=<True|False>"
and exits 0 when correct, 4 otherwise (3 without a GPU).
"""

import argparse
import json
import sys
import time

import torch


class TransformerTrain:
    def __init__(self, device):
        self.device = device

    def setup(self):
        torch.manual_seed(0)
        layers, d_model, heads, vocab = 8, 1024, 16, 32000
        self.batch, self.seq = 8, 512
        layer = torch.nn.TransformerEncoderLayer(
            d_model,
            heads,
            dim_feedforward=4 * d_model,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
            device=self.device,
        )
        self.model = torch.nn.ModuleDict(
            {
                "emb": torch.nn.Embedding(vocab, d_model, device=self.device),
                "blocks": torch.nn.TransformerEncoder(layer, layers, enable_nested_tensor=False),
                "head": torch.nn.Linear(d_model, vocab, device=self.device),
            }
        )
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        g = torch.Generator(device=self.device).manual_seed(1)
        self.tokens = torch.randint(0, vocab, (self.batch, self.seq + 1), device=self.device, generator=g)
        self.mask = torch.nn.Transformer.generate_square_subsequent_mask(self.seq, device=self.device)
        self.losses = []

    def step(self):
        inp, tgt = self.tokens[:, :-1], self.tokens[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = self.model["emb"](inp)
            h = self.model["blocks"](h, mask=self.mask, is_causal=True)
            logits = self.model["head"](h)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1))
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        self.losses.append(loss.detach())

    def validate(self):
        losses = torch.stack(self.losses).float().cpu()
        return None if torch.isfinite(losses).all() else "non-finite loss"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--json-out", required=True)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        print("ERROR: no GPU visible to torch", file=sys.stderr)
        return 3
    wl = TransformerTrain(torch.device("cuda", 0))
    wl.setup()
    torch.cuda.synchronize()
    host = []
    for i in range(args.warmup + args.iters):
        t0 = time.perf_counter()
        wl.step()
        torch.cuda.synchronize()
        if i >= args.warmup:
            host.append(time.perf_counter() - t0)
    error = wl.validate()
    with open(args.json_out, "w", encoding="utf-8") as fh:
        json.dump({"host_s": host, "correct": error is None, "correctness_error": error}, fh)
    print(f"RESULT: {args.json_out} correct={error is None}", flush=True)
    return 0 if error is None else 4


if __name__ == "__main__":
    sys.exit(main())

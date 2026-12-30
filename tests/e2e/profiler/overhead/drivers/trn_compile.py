# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""torch.compile (Inductor, Triton kernels) training of a small transformer encoder (4 layers, d 512, batch 8 x 256).

10 warm-up steps (compilation), then 40 timed steps with a device synchronize after each. Prints:
TRN median_ms=<median step time> <stepclock fields: timed span, start-up, every timed step>
"""

import statistics
import time

import stepclock
import torch
from torch import nn

torch.manual_seed(0)
m = nn.TransformerEncoder(nn.TransformerEncoderLayer(512, 8, 2048, batch_first=True), 4).cuda()
opt = torch.optim.AdamW(m.parameters(), 1e-4)
cm = torch.compile(m)
x = torch.randn(8, 256, 512, device="cuda")


def step():
    opt.zero_grad(set_to_none=True)
    cm(x).float().pow(2).mean().backward()
    opt.step()


for _ in range(10):
    step()
torch.cuda.synchronize()
ts = []
span = stepclock.Span()
span.begin()
for _ in range(40):
    t = time.perf_counter()
    step()
    torch.cuda.synchronize()
    ts.append(time.perf_counter() - t)
span.end()
print(f"TRN median_ms={1e3 * statistics.median(ts):.3f} {stepclock.fields(span, [x * 1e3 for x in ts])}")

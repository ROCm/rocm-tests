# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import datetime
import os
import time

import torch
import torch.distributed as dist

T0 = time.time()
rank = int(os.environ["RANK"])
local = int(os.environ["LOCAL_RANK"])


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] rank{rank} pid{os.getpid()} {msg}", flush=True)


log("start")
torch.cuda.set_device(local)
dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=int(os.environ.get("PG_TIMEOUT", "120"))))
log("process group ready")
torch.manual_seed(0)
model = torch.nn.Sequential(*[torch.nn.Linear(2048, 2048) for _ in range(4)]).cuda()
ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local])
opt = torch.optim.SGD(ddp.parameters(), lr=1e-3)
x = torch.randn(256, 2048, device="cuda")
for step in range(int(os.environ.get("STEPS", "20"))):
    opt.zero_grad()
    loss = ddp(x).square().mean()
    loss.backward()
    opt.step()
    torch.cuda.synchronize()
    if step % 5 == 0:
        log(f"step {step} loss {loss.item():.6f}")
dist.barrier()
log(f"done in {time.time() - T0:.1f}s")
dist.destroy_process_group()

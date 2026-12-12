#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Per-rank launcher for MPI jobs: picks the rank's GPU and wraps rank 0 alone in a profiler.

  rank_exec.py [--gpus 0,1,...] [--rank0 '<json argv prefix>'] [--rank0-cwd DIR] [--rank0-env K=V ...] -- cmd...

--gpus: ROCR_VISIBLE_DEVICES of the rank = the list entry at its node-local rank (OMPI_COMM_WORLD_LOCAL_RANK,
MPI_LOCALRANKID or SLURM_LOCALID; 0 without one). --rank0: on world rank 0 (OMPI_COMM_WORLD_RANK, PMI_RANK,
SLURM_PROCID) the command runs under that prefix (and in --rank0-cwd, with the --rank0-env variables); the other ranks
run it as is.
"""

from __future__ import annotations

import json
import os
import sys


def local_rank() -> int:
    for k in ("OMPI_COMM_WORLD_LOCAL_RANK", "MPI_LOCALRANKID", "SLURM_LOCALID"):
        if os.environ.get(k, "").isdigit():
            return int(os.environ[k])
    return 0


def world_rank() -> int:
    for k in ("OMPI_COMM_WORLD_RANK", "PMI_RANK", "SLURM_PROCID"):
        if os.environ.get(k, "").isdigit():
            return int(os.environ[k])
    return 0


def main(argv: list[str]) -> int:
    if "--" not in argv:
        sys.exit(__doc__)
    i = argv.index("--")
    opts, cmd = argv[1:i], argv[i + 1 :]
    gpus, rank0, rank0_cwd, rank0_env = "", [], "", []
    j = 0
    while j < len(opts):
        o = opts[j]
        if o == "--gpus":
            gpus = opts[j + 1]
        elif o == "--rank0":
            rank0 = json.loads(opts[j + 1])
        elif o == "--rank0-cwd":
            rank0_cwd = opts[j + 1]
        elif o == "--rank0-env":
            rank0_env.append(opts[j + 1])
        else:
            sys.exit(f"unknown option {o}\n{__doc__}")
        j += 2
    if gpus:
        lst = [g for g in gpus.split(",") if g]
        os.environ["ROCR_VISIBLE_DEVICES"] = lst[local_rank() % len(lst)]
    if world_rank() == 0 and (rank0 or rank0_env):
        for kv in rank0_env:
            k, _, v = kv.partition("=")
            os.environ[k] = v
        if rank0_cwd:
            os.makedirs(rank0_cwd, exist_ok=True)
            os.chdir(rank0_cwd)
        cmd = [*rank0, *cmd]
    os.execvp(cmd[0], cmd)  # nosec B606 - the rank's command built by the test
    return 127


if __name__ == "__main__":
    sys.exit(main(sys.argv))

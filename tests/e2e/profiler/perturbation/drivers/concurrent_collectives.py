# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Concurrent collectives on several streams, DDP on every given GPU (node side). Spec: python, workloads, ranks,
rounds.

workloads/ddp_bench.py --streams 4 --steps 30 under torchrun (one
process per GPU; the profiler prefix wraps every worker, not torchrun) without a profiler, under --kernel-trace
--rccl-trace and under --sys-trace (per-rank output, rank from RANK / WORLD_SIZE), 1800 s each, `rounds` times (default
3) with the mode order rotated each round (none, kernel_rccl, sys; then kernel_rccl, sys, none; ...). Result per mode: a
list of runs with the exit code, rank 0's DDP line, the kernel and HIP/HSA/RCCL API records of every rank (rocpd,
summed) that start inside the timed steps (the DDP line's measure_boot_ns span on the trace clock; start-up, model
build, RCCL/DDP init and the warm-up steps are not counted), all kernel records, the most frequent API names inside
the span, and the timed steps each rank ran.
"""

from __future__ import annotations

import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

RANKVARS = ["--mpi-world-rank-variable", "RANK", "--mpi-world-size-variable", "WORLD_SIZE"]
MODES = (("none", None), ("kernel_rccl", ["--kernel-trace", "--rccl-trace"]), ("sys", ["--sys-trace"]))
STEPS = 30  # timed steps; ddp_bench runs 5 untimed warm-up steps before them


def order(rounds: int) -> list[list[tuple[str, list[str] | None]]]:
    """The modes of each round, rotated by one per round."""
    return [list(MODES[r % len(MODES) :] + MODES[: r % len(MODES)]) for r in range(rounds)]


def main() -> None:
    s = n.spec()
    w, nr = s["work"], int(s["ranks"])
    out: dict = {m: [] for m, _ in MODES}
    for r, modes in enumerate(order(int(s.get("rounds", 3)))):
        for m, opts in modes:
            d = f"{w}/t_{m}_{r}"
            pre = [] if opts is None else [s["rocprofv3"], *opts, *RANKVARS, "-d", f"{d}/%rank%", "-o", "run", "--"]
            port = str(29500 + random.randrange(2000))  # nosec B311 - a free port, not security
            cmd = [
                s["python"],
                "-m",
                "torch.distributed.run",
                "--nproc_per_node",
                str(nr),
                "--master_port",
                port,
                "--no-python",
                *pre,
                s["python"],
                f"{s['workloads']}/ddp_bench.py",
                "--streams",
                "4",
                "--steps",
                str(STEPS),
            ]
            rc = n.run(cmd, f"{w}/{m}_{r}.log", 1800)
            line = n.first_line(f"{w}/{m}_{r}.log", r"^DDP")
            span = re.search(r"measure_boot_ns=(\d+):(\d+)", line or "")
            rec = n.window_records(d, int(span.group(1)), int(span.group(2))) if opts and span else {}
            run = {
                "round": r,
                "rc": rc,
                "line": line,
                "kernels_all_ranks": rec.get("kernel"),
                "api_all_ranks": rec.get("api"),
                "kernels_whole_run": rec.get("kernel_all"),
                "top_api": rec.get("top_api"),
                "span": bool(span),
                "steps_per_rank": STEPS,
            }
            out[m].append(run)
            n.log(f"round={r} mode={m} {run}")
            n.drop(d)
    n.emit(out)


if __name__ == "__main__":
    main()

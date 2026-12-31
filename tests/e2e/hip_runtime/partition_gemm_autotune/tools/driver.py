# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Driver for the partition GEMM autotune tests; runs on the node under the ROCm PyTorch Python.

Exit status: 0 pass, 1 fail, 2 the node could not run the check.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pga_cache
import pga_concurrent
import pga_core as core
import pga_low_clearance
import pga_stock


def _devices(args) -> int:
    rows = core.list_devices(args.hip)
    if args.out:
        core.write_json(Path(args.out), rows)
    for row in rows:
        print(f"hip {row['index']}: cu={row['cu']} mem={row['mem']} name={row['name']}")
    print(f"devices: {len(rows)}")
    return core.PASS


def _dmesg(args) -> int:
    core.capture_dmesg(Path(args.out))
    print(f"dmesg written to {args.out}")
    return core.PASS


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    cmd = sub.add_parser("devices")
    cmd.add_argument("--hip", type=int)
    cmd.add_argument("--out")
    cmd.set_defaults(run=_devices)

    cmd = sub.add_parser("dmesg")
    cmd.add_argument("--out", required=True)
    cmd.set_defaults(run=_dmesg)

    cmd = sub.add_parser("cache-phase")
    cmd.add_argument("--tag", choices=("source", "baseline", "foreign"), required=True)
    cmd.add_argument("--art", required=True)
    cmd.set_defaults(run=pga_cache.phase_main)

    cmd = sub.add_parser("cache-report")
    cmd.add_argument("--art", required=True)
    cmd.add_argument("--original", required=True)
    cmd.add_argument("--target", required=True)
    cmd.add_argument("--memory", default="")
    cmd.set_defaults(run=pga_cache.report_main)

    cmd = sub.add_parser("concurrent")
    cmd.add_argument("--art", required=True)
    cmd.set_defaults(run=pga_concurrent.concurrent_main)

    cmd = sub.add_parser("low-clearance")
    cmd.add_argument("--art", required=True)
    cmd.add_argument("--dmesg-before", required=True)
    cmd.set_defaults(run=pga_low_clearance.low_clearance_main)

    cmd = sub.add_parser("stock")
    cmd.add_argument("--mode", required=True)
    cmd.add_argument("--spx-devices", required=True)
    cmd.add_argument("--art", required=True)
    cmd.set_defaults(run=pga_stock.stock_main)

    # Worker processes launched by the commands above.
    cmd = sub.add_parser("cache-shape")
    cmd.add_argument("--m", type=int, required=True)
    cmd.add_argument("--n", type=int, required=True)
    cmd.add_argument("--k", type=int, required=True)
    cmd.add_argument("--art", required=True)
    cmd.add_argument("--seed", type=int, default=core.SEED)
    cmd.add_argument("--rtol", type=float, default=core.RTOL)
    cmd.add_argument("--atol", type=float, default=core.ATOL)
    cmd.add_argument("--max-tuning-ms", type=int, default=pga_cache.MAX_TUNING_MS)
    cmd.add_argument("--baseline-dir")
    cmd.set_defaults(run=pga_cache.shape_worker)

    cmd = sub.add_parser("conc-worker")
    cmd.add_argument("--role", choices=("tune", "load", "replay"), required=True)
    cmd.add_argument("--m", type=int, default=1024)
    cmd.add_argument("--n", type=int, default=1024)
    cmd.add_argument("--k", type=int, default=1024)
    cmd.add_argument("--max-tuning-ms", type=int)
    cmd.add_argument("--barrier-timeout", type=float, default=pga_concurrent.BARRIER_TIMEOUT)
    cmd.add_argument("--stop-file")
    cmd.add_argument("--ready-file")
    cmd.add_argument("--arrived-file")
    cmd.add_argument("--peer-arrived-file")
    cmd.add_argument("--evidence-file")
    cmd.set_defaults(run=pga_concurrent.worker_main)

    cmd = sub.add_parser("lowc-worker")
    cmd.add_argument("--role", choices=("fit", "oversize"), required=True)
    cmd.add_argument("--side", type=int, required=True)
    cmd.add_argument("--result", required=True)
    cmd.set_defaults(run=pga_low_clearance.worker_main)

    cmd = sub.add_parser("stock-worker")
    cmd.add_argument("--side", type=int, required=True)
    cmd.add_argument("--result", required=True)
    cmd.set_defaults(run=lambda args: pga_stock.gemm_worker(args.side, Path(args.result)))
    return parser


def main() -> int:
    core.install_signal_handlers()
    args = _build_parser().parse_args()
    try:
        return int(args.run(args))
    except core.PreconditionError as exc:
        print(f"precondition: {exc}")
        return core.PRECONDITION


if __name__ == "__main__":
    sys.exit(main())

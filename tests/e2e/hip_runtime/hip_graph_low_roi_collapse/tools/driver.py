#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Drivers for the HIP graph low-ROI collapse tests.

Each subcommand owns one test. The C++ workloads only produce numbers; every pass/fail
decision is made here, so thresholds can change without a rebuild.

Structural signals (barrier counts, gate verdicts, queue spread) are exact and gate the
result. Timing is compared as a median ratio or against a generous ceiling, never as a
single absolute sample.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import hgl_aql_stress
import hgl_barrier_cost
import hgl_core as core
import hgl_deps_correctness
import hgl_latency_topology
import hgl_pyfr_run


class Parser(argparse.ArgumentParser):
    """argparse exits 2 on a bad argument, which the wrapper reads as "skipped".

    Exit with the usage code the C++ workloads use, so a typo in a test argument is
    reported as a failure instead of being quietly ignored.
    """

    def error(self, message):
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        sys.exit(core.USAGE)


def count_int(text: str) -> int:
    """A count that may legitimately be zero, such as a warmup."""
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more, got {value}")
    return value


def positive_int(text: str) -> int:
    """A count of 0 or less makes every downstream check vacuous."""
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more, got {value}")
    return value


def _add_pyfr(sub, kw: dict) -> None:
    p = sub.add_parser("pyfr", help="PyFR 2D couette throughput", **kw)
    p.add_argument("--venv", required=True, help="virtualenv holding PyFR")
    p.add_argument("--case-dir", required=True, help="directory holding the couette mesh and config")
    p.add_argument("--steps", type=positive_int, nargs=2, default=(1000, 5000), help="short and long step counts")
    p.add_argument("--log-steps", type=positive_int, default=20, help="steps for the separate logging run")
    p.add_argument("--min-speedup", type=float, default=0.85, help="lowest default / mode-2 throughput ratio")
    p.set_defaults(func=hgl_pyfr_run.run)


def _add_graph_tests(sub, kw: dict) -> None:
    p = sub.add_parser("tiny_deps", help="tiny-kernel graphs with dependencies", **kw)
    p.add_argument("--launches", type=positive_int, default=2000)
    p.add_argument("--warmup", type=count_int, default=100)
    p.add_argument("--max-us", type=float, default=150.0, help="absolute backstop on us per launch")
    p.add_argument("--max-api-us", type=float, default=40.0, help="ceiling on hipGraphLaunch as rocprofv3 measures it")
    # The default path must stay near the faster of the two forced paths.
    p.add_argument(
        "--max-default-ratio",
        type=float,
        default=1.25,
        help="how much slower than the faster of collapsed and multi-stream the default path may be",
    )
    p.set_defaults(func=hgl_deps_correctness.run_deps)

    p = sub.add_parser("correctness", help="collapse correctness and performance", **kw)
    p.add_argument("--iterations", type=positive_int, default=200)
    p.set_defaults(func=hgl_deps_correctness.run_correctness)

    p = sub.add_parser("barrier_cost", help="barrier packet cost sweep", **kw)
    p.add_argument("--launches", type=positive_int, default=500)
    p.add_argument("--trace-launches", type=positive_int, default=2, help="launches per point during the trace")
    p.add_argument("--no-trace", action="store_true", help="skip the barrier overhead trace")
    # A floor, not just a positive value: a near-zero benefit is indistinguishable from
    # collapse not happening.
    p.add_argument(
        "--min-barrier-growth-us",
        type=float,
        default=5.0,
        help="benefit below which forced collapse is reported as not paying (warning only)",
    )
    p.set_defaults(func=hgl_barrier_cost.run)

    p = sub.add_parser("launch_latency", help="graph launch latency", **kw)
    p.add_argument("--launches", type=positive_int, default=2000)
    p.add_argument("--warmup", type=count_int, default=100)
    p.add_argument("--max-overhead-us", type=float, default=40.0, help="ceiling on fixed cost per launch")
    p.add_argument("--min-fit", type=float, default=0.98, help="lowest r2 at which the fixed/per-node split is trusted")
    p.set_defaults(func=hgl_latency_topology.run_latency)

    p = sub.add_parser("topology", help="topology collapse decisions", **kw)
    p.add_argument("--launches", type=positive_int, default=200)
    # Collapsing folds the graph onto the launch stream, which is one hardware queue.
    # Allowing 2 would accept a graph that only half collapsed.
    p.add_argument("--max-collapsed-queues", type=int, default=1)
    p.set_defaults(func=hgl_latency_topology.run_topology)

    p = sub.add_parser("aql_stress", help="doorbell / dispatch gap stress", **kw)
    p.add_argument("--count", type=positive_int, default=200000, help="launches per mode")
    p.add_argument("--timing-repeats", type=positive_int, default=3, help="timed repetitions; the median is used")
    p.add_argument("--watchdog", type=int, default=120, help="seconds without progress before declaring a stall")
    p.add_argument("--no-counters", action="store_true", help="skip the CPC hardware counter pass")
    p.set_defaults(func=hgl_aql_stress.run)


def main() -> None:
    core.install_signal_handlers()
    common = Parser(add_help=False)
    common.add_argument("--repeats", type=positive_int, default=core.REPEATS, help="timed repetitions; median is used")
    p = Parser(description=__doc__)
    p.add_argument("--out", help="write collected metrics here as JSON")
    sub = p.add_subparsers(dest="cmd", required=True)
    kw = {"parents": [common]}
    _add_pyfr(sub, kw)
    _add_graph_tests(sub, kw)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

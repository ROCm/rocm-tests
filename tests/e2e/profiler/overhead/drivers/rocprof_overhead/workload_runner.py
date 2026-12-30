# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Child entry point: run one workload and write a JSON result.

    python -m rocprof_overhead.workload_runner --workload launch_bound \
        --warmup 10 --iters 50 --json-out result.json [--param kernels=2000]

Timing per iteration: host ``perf_counter`` around ``step()`` plus a device
synchronize, and a GPU-side event pair on the current stream.  The setup,
warm-up and measured phases are wrapped in roctx ranges so a trace can be
windowed to exactly the iterations that were timed.
"""

import argparse
import json
import os
import platform
import sys
import time

_T_START = time.time()

import torch  # noqa: E402

from rocprof_overhead import (  # noqa: E402
    ITER_RANGE,
    MEASURE_RANGE,
    SETUP_RANGE,
    WARMUP_RANGE,
    roctx,
)
from rocprof_overhead.workloads import WORKLOADS  # noqa: E402


def parse_params(items):
    params = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--param expects key=value, got {item!r}")
        params[key] = value
    return params


def under_profiler() -> bool:
    preload = os.environ.get("LD_PRELOAD", "")
    return "rocprofiler-sdk-tool" in preload or bool(os.environ.get("ROCP_TOOL_LIBRARIES"))


def run_iterations(wl, count, iter_markers):
    host, gpu, units = [], [], []
    for _ in range(count):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        with roctx.range_(ITER_RANGE, iter_markers):
            start.record()
            u = wl.step()
            end.record()
            torch.cuda.synchronize()
        host.append(time.perf_counter() - t0)
        gpu.append(start.elapsed_time(end) / 1000.0)
        units.append(u)
    return host, gpu, units


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workload", required=True, choices=sorted(WORKLOADS))
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--param", action="append", help="workload parameter key=value")
    ap.add_argument(
        "--iter-markers", action="store_true", help="emit a roctx range per iteration (adds marker cost when traced)"
    )
    ap.add_argument("--json-out", required=True)
    args = ap.parse_args(argv)

    if not torch.cuda.is_available():
        print("PROFILER_TEST_ERROR: no GPU visible to torch", file=sys.stderr)
        return 3

    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    params = parse_params(args.param)
    wl = WORKLOADS[args.workload](device, params)

    t_setup = time.perf_counter()
    with roctx.range_(SETUP_RANGE):
        wl.setup()
        torch.cuda.synchronize()
    setup_s = time.perf_counter() - t_setup

    t_warm = time.perf_counter()
    with roctx.range_(WARMUP_RANGE):
        run_iterations(wl, args.warmup, False)
    warmup_s = time.perf_counter() - t_warm

    wl.begin_measure()
    t_meas = time.perf_counter()
    measure_epoch_start = time.time()
    with roctx.range_(MEASURE_RANGE):
        host, gpu, units = run_iterations(wl, args.iters, args.iter_markers)
    measure_s = time.perf_counter() - t_meas
    measure_epoch_end = time.time()

    error = wl.validate()
    props = torch.cuda.get_device_properties(device)
    result = {
        "workload": args.workload,
        "unit": wl.unit,
        "params": params,
        "warmup": args.warmup,
        "iters": args.iters,
        "iter_markers": args.iter_markers,
        "host_s": host,
        "gpu_s": gpu,
        "units": units,
        "setup_s": setup_s,
        "warmup_s": warmup_s,
        "measure_s": measure_s,
        "measure_epoch": [measure_epoch_start, measure_epoch_end],
        "process_epoch_start": _T_START,
        "process_epoch_written": time.time(),
        "correct": error is None,
        "correctness_error": error,
        "extra": wl.extra_metrics(),
        "env": {
            "under_profiler": under_profiler(),
            "roctx_library": roctx.library_path(),
            "torch": torch.__version__,
            "hip": getattr(torch.version, "hip", None),
            "device_name": props.name,
            "gcn_arch": getattr(props, "gcnArchName", None),
            "host": platform.node(),
            "pid": os.getpid(),
        },
    }
    with open(args.json_out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(f"PROFILER_TEST_RESULT: {args.json_out} correct={result['correct']}")
    return 0 if error is None else 4


if __name__ == "__main__":
    sys.exit(main())

# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Helpers of the node-side case drivers: verdict line, log prefix, record counting, hardware facts from the test.

A driver ends with exactly one line ``PROFILER_CASE_VERDICT {json}`` (status, evidence, new and known findings) that
the test turns into its outcome. Known findings are labels ending in ``(<known-defect key>)``.

Variables set by the test: PROFILER_TEST_ID (log prefix), PROFILER_TEST_GPU_ARCH (target the programs were built for),
PROFILER_TEST_HW (JSON hardware profile of the GPU under test), PROFILER_TEST_NODE_HELPER (directory of the node
helper, which has attach_session.py), PROFILER_TEST_BUILD (build directory of the area's programs),
ROCM_TEST_PROFILER_CLOCK_GAP_S (harness check of the clock-gap rule).
"""

import collections
import csv
import json
import os
from pathlib import Path
import re
import sys
import time

TEST = os.environ.get("PROFILER_TEST_ID", "case")
if os.environ.get("PROFILER_TEST_NODE_HELPER"):
    sys.path.insert(0, os.environ["PROFILER_TEST_NODE_HELPER"])


def setup(default):
    """The test id used in log lines (PROFILER_TEST_ID wins); returns it."""
    global TEST
    TEST = os.environ.get("PROFILER_TEST_ID", default)
    return TEST


def verdict(v, ev, new=None, known=None, reported=None, checked=None):
    """Print the verdict line and exit (0 PASS or SKIP, 1 FAIL, 2 otherwise). checked: the known-defect keys whose
    checks ran in this run (None: not stated)."""
    doc = {"status": v, "evidence": ev, "new": list(new or []), "known": list(known or []), "reported": reported or []}
    if checked is not None:
        doc["checked"] = sorted(set(checked))
    print("PROFILER_CASE_VERDICT " + json.dumps(doc, default=str), flush=True)
    sys.exit(0 if v == "PASS" or v.startswith("SKIP") else 1 if v == "FAIL" else 2)


def checked_keys(ran, rules):
    """Known-defect keys whose checks ran: *rules* are (case or None for any case, modes or None for any mode, key),
    *ran* the (case, mode) pairs this run judged."""
    return sorted(
        {
            key
            for case, modes, key in rules
            if any((case is None or c == case) and (modes is None or m in modes) for c, m in ran)
        }
    )


def log(msg):
    print(f"[{TEST}] {msg}", flush=True)


def no_core():
    """preexec_fn for profiled children: no core files (a GPU fault core is about 9 GB)."""
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def parse_case(txt, prefix="CASE"):
    """key=value pairs of the last '<prefix> <name> k=v ...' line."""
    m = re.findall(rf"^{prefix} \S+ (.*)$", txt, re.M)
    return dict(re.findall(r"(\w+)=(\S+)", m[-1])) if m else {}


def norm_kernel(name):
    """Kernel name without arguments and without the code-object descriptor suffix (.kd, ' [clone .kd]')."""
    return re.sub(r"(\.kd| \[clone \.kd\])$", "", name.split("(")[0])


def kernel_records(d):
    """Counter of kernel names over every *kernel_trace.csv below d. Rows of a file that cannot be read to the end
    count up to that point and are logged, so a short count can be told from a broken file."""
    c = collections.Counter()
    for f in Path(d).rglob("*kernel_trace.csv"):
        try:
            with open(f, newline="", errors="replace") as fh:
                for r in csv.DictReader(fh):
                    if r.get("Kernel_Name") is None:
                        raise KeyError("Kernel_Name")
                    c[norm_kernel(r["Kernel_Name"])] += 1
        except (OSError, KeyError, csv.Error) as e:
            print(f"[{TEST}] kernel_records: {f} not fully readable ({e.__class__.__name__}: {e})", file=sys.stderr)
    return c


def gpu_arch():
    return os.environ.get("PROFILER_TEST_GPU_ARCH", "")


def build_file(name):
    """Path of a program of the area's build directory, or None when it is not there."""
    p = Path(os.environ.get("PROFILER_TEST_BUILD", ".")) / name
    return p if p.exists() else None


def hw():
    try:
        return json.loads(os.environ.get("PROFILER_TEST_HW", "{}"))
    except ValueError:
        return {}


def hw_supports(feature):
    """pcs, pcs_host_trap, pcs_stochastic, spm, att, xnack. True for the rocprofv3-avail features when rocprofv3-avail
    failed: unknown is not unsupported, so the test runs and shows the tool's error instead of skipping."""
    p = hw()
    if p.get("avail_ok") is False and feature in ("pcs", "pcs_host_trap", "pcs_stochastic", "spm"):
        return True
    if p.get("pcs_busy") and feature in ("pcs", "pcs_host_trap", "pcs_stochastic"):
        return True  # another process may be PC sampling: the listing showed only its configuration
    methods = p.get("pcs_methods", [])
    return {
        "pcs": bool(methods),
        "pcs_host_trap": "host_trap" in methods,
        "pcs_stochastic": "stochastic" in methods,
        "spm": bool(p.get("spm")),
        "att": bool(p.get("att")),
        "xnack": bool(p.get("xnack")),
    }.get(feature, False)


# torch.profiler checks that fail when Kineto drops every GPU record
TPROF_EMPTY_CHECKS = {"tprof_gpu_empty", "tprof_gpu_empty_with_proton", "compiled_kernels_missing", "replays_missing"}


def clock_gap_s():
    """CLOCK_BOOTTIME minus CLOCK_MONOTONIC in seconds: the time this host spent suspended since boot."""
    v = os.environ.get("ROCM_TEST_PROFILER_CLOCK_GAP_S")
    if v:
        return float(v)
    return (time.clock_gettime_ns(time.CLOCK_BOOTTIME) - time.clock_gettime_ns(time.CLOCK_MONOTONIC)) / 1e9


def clock_gap_tag(check, mode):
    """The clock-gap known defect for an empty torch.profiler result on a host that was suspended: Kineto maps
    rocprofiler-sdk's CLOCK_BOOTTIME time stamps with a CLOCK_MONOTONIC offset, so every GPU record falls outside its
    window."""
    return "kineto_clock_gap" if check in TPROF_EMPTY_CHECKS and "tprof" in mode and clock_gap_s() > 1.0 else ""


def glibc_version():
    """(major, minor) of the C library, (0, 0) when unknown."""
    try:
        m = re.search(r"glibc (\d+)\.(\d+)", os.confstr("CS_GNU_LIBC_VERSION") or "")
    except (ValueError, OSError):
        m = None
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)

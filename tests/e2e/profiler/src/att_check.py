# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Read rocprofv3 thread-trace (--att) output directories.

  att_check.py ref <dir>                       median traced waves of an output holding one dispatch
  att_check.py sel <dir> "<ids>"               outputs (dispatch ids) against the expected ids
  att_check.py cons <dir> "<ids>" <n> <ref>    outputs and dispatches per output against n dispatches each
  att_check.py se <dir> [min_bytes=20000]      .att bytes per shader engine, empty engines, traced waves

Each output is one ATT trace named after its first dispatch (stats_ui_output_agent_<a>_dispatch_<id>.csv, written by
the decoder). Traced waves of a kernel = hit count of the first instruction after the kernel's header row ("; ...");
dispatches in an output = its traced waves / the waves of one dispatch (ref).
"""

import csv
import glob
import os
import re
import statistics
import sys


def outputs(d):
    res = {}
    for f in glob.glob(f"{d}/**/stats_ui_output_agent_*_dispatch_*.csv", recursive=True):
        did = int(re.search(r"_dispatch_(\d+)\.csv$", f).group(1))
        waves, take, kernels = 0, False, 0
        with open(f) as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            if r["Instruction"].startswith("; "):
                take, kernels = True, kernels + 1
            elif take:
                waves += int(r["Hitcount"])
                take = False
        res[did] = (waves, kernels)
    return res


def ids(s):
    return sorted(int(x) for x in s.replace(",", " ").split())


def main(argv):
    cmd, d = argv[1], argv[2]
    out = outputs(d)
    if cmd == "ref":
        one = [w for w, k in out.values() if k == 1 and w > 0]
        print(statistics.median(one) if one else 0)
    elif cmd == "sel":
        got = sorted(out)
        print(f"ids={','.join(map(str, got)) or '-'} match={int(got == ids(argv[3]))}")
    elif cmd == "cons":
        want, n, ref = ids(argv[3]), int(argv[4]), float(argv[5])
        got = sorted(out)
        disp = [round(out[k][0] / ref, 2) if ref else 0 for k in got]
        ok = got == want and all(round(x) == n for x in disp)
        print(
            f"ids={','.join(map(str, got)) or '-'} "
            f"dispatches_per_output={','.join(map(str, disp)) or '-'} match={int(ok)}"
        )
    elif cmd == "se":
        lim = int(argv[3]) if len(argv) > 3 else 20000
        sz = {}
        for f in glob.glob(f"{d}/**/*.att", recursive=True):
            m = re.search(r"shader_engine_(\d+)_", os.path.basename(f))
            if m:
                sz[int(m.group(1))] = sz.get(int(m.group(1)), 0) + os.path.getsize(f)
        empty = sorted(s for s, b in sz.items() if b < lim)
        waves = sum(w for w, _ in out.values())
        print(f"se_files={len(sz)} empty_se={','.join(map(str, empty)) or '-'} traced_waves={waves} outputs={len(out)}")
    else:
        sys.exit(f"unknown command {cmd}")


if __name__ == "__main__":
    main(sys.argv)

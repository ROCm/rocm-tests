# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Count GPU kernel events per torch.profiler (Kineto) trace file under a directory.

  count_torch_traces.py <dir>

Prints: TRACES files=<n> files_with_kernels=<m> kernels=<total> bytes=<total size> unreadable=<u> per_file=<k1,k2,...>
(per_file -1 and unreadable count files that are not valid JSON: truncated or still being written, not empty traces).
"""

import glob
import gzip
import json
import os
import sys

files = sorted(
    f
    for f in glob.glob(os.path.join(sys.argv[1], "**", "*.json*"), recursive=True)
    if f.endswith((".json", ".json.gz"))
)
counts, size = [], 0
for f in files:
    size += os.path.getsize(f)
    try:
        with gzip.open(f, "rt") if f.endswith(".gz") else open(f) as fh:
            ev = json.load(fh).get("traceEvents", [])
        counts.append(sum(1 for e in ev if e.get("cat") == "kernel"))
    except (OSError, ValueError, EOFError, AttributeError):
        counts.append(-1)
print(
    f"TRACES files={len(files)} files_with_kernels={sum(1 for c in counts if c > 0)} "
    f"kernels={sum(c for c in counts if c > 0)} bytes={size} unreadable={counts.count(-1)} "
    f"per_file={','.join(map(str, counts))}"
)

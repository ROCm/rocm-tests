# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Count kernel records per process in a rocprofv3 CSV output tree.

  python3 count_by_pid.py <output_dir> [kernel_substring ...]
Prints one line per process directory that has a kernel_trace.csv: pid, total records, and records whose
name contains each substring. Also lists process directories with no kernel trace.
"""

import csv
import pathlib
import sys


def main():
    root = pathlib.Path(sys.argv[1])
    subs = sys.argv[2:]
    files = sorted(root.rglob("*kernel_trace.csv"))
    seen = set()
    for f in files:
        prefix = f.name.split("_")[0]
        pid = prefix if prefix.isdigit() else f.parent.name
        seen.add(f.parent)
        with open(f) as fh:
            rows = list(csv.DictReader(fh))
        parts = [f"pid={pid}", f"records={len(rows)}"]
        for s in subs:
            parts.append(f"{s}={sum(s in r['Kernel_Name'] for r in rows)}")
        print("  TRACE " + " ".join(parts))
    for d in sorted({p.parent for p in root.rglob("*") if p.is_file()} - seen):
        print(f"  NO_KERNEL_TRACE dir={d.relative_to(root)} files={sorted(x.name for x in d.iterdir())[:4]}")
    if not files:
        print("  no kernel_trace.csv at all")


if __name__ == "__main__":
    main()

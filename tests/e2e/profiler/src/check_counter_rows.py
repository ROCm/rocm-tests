# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Compare a rocprofv3 CSV output directory's kernel trace with its counter rows.

  check_counter_rows.py <output dir> <counters per dispatch>

First line: "dispatches=<n> with_counter_rows=<n> missing=<n>"; then the dispatches with fewer counter rows than
counters requested, as runs of consecutive ids, and their kernels. Exit status 1 when any dispatch lacks counter rows.

  check_counter_rows.py --outputs <counter_collection.csv> <results.db> <direct_points.csv> <converted_points.csv>

One single-counter run's values across its four outputs (CSV, rocpd database, direct -f pftrace, rocpd convert -f
pftrace). The points files are trace_processor_shell results of
"select ts, value, count(*) copies from counter group by ts, value;"; a dispatch is found in a Perfetto file at its
start timestamp, where both writers put the dispatch's value. Prints one row per field and one column per output,
then a last line "dispatches=<n> match_csv=<n> match_rocpd=<n> match_direct=<n> match_convert=<n> wrong=<outputs>|-".
Exit status 1 when any output differs from the CSV value of any dispatch.

  check_counter_rows.py --csv-ref <counter_collection.csv> <kernel substring>

The CSV reference itself: "rows=<n> values=<value>:<rows>,..." of the kernel's rows (the case compares them with the
dispatches it launched and the value each must have).
"""

import collections
import csv
import glob
import sqlite3
import sys

COLS = ["csv", "rocpd", "direct", "convert"]


def perfetto_points(path):
    """{ts: [(value, copies)]} from a trace_processor_shell CSV result ({} for a missing or empty file)."""
    pts = {}
    try:
        with open(path, newline="") as f:
            rows = csv.reader(f)
            next(rows, None)
            for r in rows:
                if len(r) < 3:
                    continue
                try:
                    pts.setdefault(int(float(r[0])), []).append((float(r[1]), int(float(r[2]))))
                except ValueError:
                    continue
    except OSError:
        pass
    return pts


def compare_outputs(csv_path, db_path, pf_path, cv_path):
    """(table rows [(field, [cell per output], wrong outputs)], summary dict)."""
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    db = {}
    try:
        con = sqlite3.connect(db_path)
        db = {
            int(d): (float(v), s)
            for d, v, s in con.execute("select dispatch_id, value, start from counters_collection")
        }
    except sqlite3.Error:
        pass
    pf, cv = perfetto_points(pf_path), perfetto_points(cv_path)

    def at(pts, r):
        return [v for v, _ in pts.get(int(r["Start_Timestamp"]), [])]

    def matches(pts):
        return sum(1 for r in rows if at(pts, r) == [float(r["Counter_Value"])])

    n = len(rows)
    m = {
        "csv": n,
        "rocpd": sum(1 for r in rows if db.get(int(r["Dispatch_Id"]), (None,))[0] == float(r["Counter_Value"])),
        "direct": matches(pf),
        "convert": matches(cv),
    }
    samples = [
        str(n),
        str(len(db)),
        str(sum(c for p in pf.values() for _, c in p)),
        str(sum(c for p in cv.values() for _, c in p)),
    ]
    npoints = (
        5 * n + 2
    )  # a correct Perfetto track: 5 points per dispatch (0, value, value, 0, 0) plus 2 at the run boundaries
    allv = sorted({float(r["Counter_Value"]) for r in rows})

    def nonzero(vals):
        return " ".join(f"{v:g}" for v in sorted({v for v in vals if v != 0})) or "none"

    distinct = [
        nonzero(allv),
        nonzero(v for v, _ in db.values()),
        nonzero(v for p in pf.values() for v, _ in p),
        nonzero(v for p in cv.values() for v, _ in p),
    ]
    table = [
        (
            f"dispatches (of {n}) whose value equals the CSV value",
            [str(m[c]) for c in COLS],
            [c for c in COLS if m[c] != n],
        ),
        (
            f"records/samples in the whole file (expected {n} records, {npoints} Perfetto points)",
            samples,
            [c for c, x, e in zip(COLS, samples, [n, n, npoints, npoints], strict=False) if x != str(e)],
        ),
        (
            "distinct non-zero values in the file",
            distinct,
            [c for c, x in zip(COLS, distinct, strict=False) if x != distinct[0]],
        ),
    ]
    wrong = [c for c in COLS if m[c] != n]
    return table, dict(dispatches=n, **{f"match_{c}": m[c] for c in COLS}, wrong=",".join(wrong) or "-")


def outputs_main(args):
    table, s = compare_outputs(*args[:4])
    w0 = max(len(f) for f, _, _ in table) + 2
    print("field".ljust(w0) + "".join(c.ljust(14) for c in COLS) + "wrong in")
    for f, cells, bad in table:
        print(f.ljust(w0) + "".join(x[:40].ljust(14) for x in cells) + (",".join(bad) or "-"))
    print(" ".join(f"{k}={v}" for k, v in s.items()))
    return 1 if s["wrong"] != "-" else 0


def rows_main(d, want):
    kt = {}
    for f in glob.glob(f"{d}/**/*kernel_trace.csv", recursive=True):
        with open(f) as fh:
            for r in csv.DictReader(fh):
                kt[int(r["Dispatch_Id"])] = r["Kernel_Name"]
    cc = collections.Counter()
    for f in glob.glob(f"{d}/**/*counter_collection.csv", recursive=True):
        with open(f) as fh:
            for r in csv.DictReader(fh):
                cc[int(r["Dispatch_Id"])] += 1
    miss = sorted(k for k in kt if cc.get(k, 0) < want)
    runs, start, prev = [], None, None
    for k in miss:
        if prev is None or k != prev + 1:
            if start is not None:
                runs.append((start, prev))
            start = k
        prev = k
    if start is not None:
        runs.append((start, prev))
    kinds = collections.Counter(kt[k].split("(")[0][:70] for k in miss)
    print(f"dispatches={len(kt)} with_counter_rows={len(kt) - len(miss)} missing={len(miss)}")
    print("missing runs (first id, last id, length):", [(a, b, b - a + 1) for a, b in runs][:20])
    print("kernels in the missing runs:", dict(kinds.most_common(6)))
    return 1 if miss else 0


def csv_reference(csv_path, kernel):
    """(rows of *kernel* (substring of Kernel_Name), {value: rows}) of a counter_collection.csv."""
    vals = collections.Counter()
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            if kernel in (r.get("Kernel_Name") or ""):
                try:
                    vals[float(r["Counter_Value"])] += 1
                except (KeyError, TypeError, ValueError):
                    vals[float("nan")] += 1
    return sum(vals.values()), dict(vals)


def csv_ref_main(args):
    n, vals = csv_reference(args[0], args[1])
    print(f"rows={n} values=" + (",".join(f"{v:g}:{c}" for v, c in sorted(vals.items())) or "-"))
    return 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["--csv-ref"]:
        sys.exit(csv_ref_main(sys.argv[2:]))
    if sys.argv[1:2] == ["--outputs"]:
        sys.exit(outputs_main(sys.argv[2:]))
    sys.exit(rows_main(sys.argv[1], int(sys.argv[2])))

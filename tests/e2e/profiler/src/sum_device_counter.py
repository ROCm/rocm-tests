# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Sum a rocprof-sys device counter (rocpd output) over a run.

Usage: sum_device_counter.py <output_dir> [COUNTER]
Prints the sample count, whether the per-sample totals are monotonic (cumulative) and the total.
No database, or a database that does not define the counter (wrong name, session never configured): total=NA and
exit status 2, so callers do not read a setup failure as a measured 0.
"""

import collections
import glob
import itertools
import sqlite3
import sys

out_dir = sys.argv[1]
counter = sys.argv[2] if len(sys.argv) > 2 else "SQ_WAVES"
dbs = sorted(glob.glob(f"{out_dir}/**/rocpd-*.db", recursive=True))
if not dbs:
    print(f"{counter}: samples=0 monotonic=NA total=NA reason=no_rocpd_database")
    sys.exit(2)
db = sqlite3.connect(dbs[-1])
try:
    pmc_ids = {r[0] for r in db.execute("select id from rocpd_info_pmc where name like ?", (counter + "[%",))}
except sqlite3.Error as e:
    print(f"{dbs[-1]}: {e}", file=sys.stderr)
    print(f"{counter}: samples=0 monotonic=NA total=NA reason=unreadable_database")
    sys.exit(2)
if not pmc_ids:
    print(f"{counter}: samples=0 monotonic=NA total=NA reason=counter_not_in_database")
    sys.exit(2)
per_ts = collections.defaultdict(float)
for ts, pmc_id, value in db.execute(
    "select s.timestamp, e.pmc_id, e.value from rocpd_sample s "
    "join rocpd_pmc_event e on e.id = s.event_id and e.guid = s.guid"
):
    if pmc_id in pmc_ids:
        per_ts[ts] += value
series = [per_ts[t] for t in sorted(per_ts)]
monotonic = all(b >= a for a, b in itertools.pairwise(series))
total = (series[-1] if monotonic else sum(series)) if series else 0
print(f"{counter}: samples={len(series)} monotonic={monotonic} total={total:.0f}")

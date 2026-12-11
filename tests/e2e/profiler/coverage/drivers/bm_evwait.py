# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which threads burn CPU during blocking waits under a profiler, and where they are, node side.

  bm_evwait.py --rocm R --out O --gpu G --hw HW.json --bin BUILD_DIR [modes...]

Per mode: event_wait_bench's per-thread CPU over 2 s (top 5 lines ``   <tid> <comm> <cpu>%``), a perf profile by
thread and symbol, and the stacks of threads above 50% (perf and gdb need root or passwordless sudo). Every mode ends
with ``== <mode> end rc= hung=`` (``== <mode> target_not_found rc= hung=`` when the benchmark was gone after 3 s); a run
still going RUN_LIMIT_S after the probes is killed with its process tree (hung=1).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

import labcommon as lc
import waits

# event_wait_bench 300 50 runs about 15 s: still running this long after the probes, it hangs
RUN_LIMIT_S = 600


def snap(pid: int) -> dict[str, tuple[str, int]]:
    out = {}
    for t in Path(f"/proc/{pid}/task").glob("*"):
        st = lc.read(t / "stat")
        if not st:
            continue
        c = st[st.find("(") + 1 : st.rfind(")")].replace(" ", "_")
        f = st[st.rfind(")") + 2 :].split()
        out[t.name] = (c, int(f[11]) + int(f[12]))
    return out


def main() -> int:  # noqa: C901 - one section per probe, as the oracle reads them
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--hw")
    ap.add_argument("--bin", required=True)
    ap.add_argument("modes", nargs="*")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env = lc.base_env(a.rocm, a.gpu)
    v3, b = f"{a.rocm}/bin/rocprofv3", f"{a.bin}/event_wait_bench"
    if not os.access(b, os.X_OK):
        lc.log(f"LAB_INFRA_ERROR missing_binary={b}")
        return 1
    tmp = Path(tempfile.mkdtemp())
    hz = os.sysconf("SC_CLK_TCK")
    for mode in a.modes or ["bare", "kernel", "sys", "pmc"]:
        o = ["-d", str(tmp / "t"), "-o", "run", "--"]
        pre = {
            "bare": [],
            "kernel": [v3, "--kernel-trace", *o],
            "sys": [v3, "--sys-trace", *o],
            "pmc": [v3, "--pmc", "SQ_WAVES", *o],
        }[mode]
        lf = open(out / f"{mode}.log", "w")  # noqa: SIM115 - closed below
        w = subprocess.Popen(
            [*pre, b, "300", "50"], env=env, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL
        )
        lf.close()
        time.sleep(3)
        pid = w.pid if w.poll() is None else None
        if not pid:
            rc, hung = waits.wait_or_kill(w, RUN_LIMIT_S)
            lc.log(f"== {mode} target_not_found rc={rc} hung={hung}")
            continue
        s0 = snap(pid)
        time.sleep(2)
        s1 = snap(pid)
        rows = []
        for tid, (c, t1) in s1.items():
            dt = t1 - s0.get(tid, (c, t1))[1]
            if dt > 0:
                rows.append((dt * 100 / hz / 2, tid, c))
        rows.sort(reverse=True)
        lc.log(f"== {mode} pid={pid}  per-thread CPU% over 2 s (top 5)")
        for pct, tid, c in rows[:5]:
            lc.log(f"   {tid:<8} {c:<18} {pct:5.1f}%")
        pdata = tmp / "p.data"
        lc.run(
            [
                *lc.sudo_prefix(),
                "perf",
                "record",
                "-F",
                "999",
                "-g",
                "-o",
                str(pdata),
                "-p",
                str(pid),
                "--",
                "sleep",
                "2",
            ],
            env=env,
            timeout=120,
        )
        _rc, rep, _ = lc.capture(
            [
                *lc.sudo_prefix(),
                "perf",
                "report",
                "-i",
                str(pdata),
                "--stdio",
                "--no-children",
                "--sort",
                "tid,sym",
                "--percent-limit",
                "3",
            ],
            env=env,
            timeout=300,
        )
        top = [x for x in rep.splitlines() if re.match(r"^ +[0-9]", x)][:12]
        (out / f"{mode}_perf_tid_sym.txt").write_text("\n".join(top))
        lc.log("   perf (tid, symbol):")
        for x in top:
            lc.log(f"     {x}"[:150])
        for pct, tid, _c in rows[:5]:
            if pct < 50:
                continue
            _rc, thr, _ = lc.capture(
                [*lc.sudo_prefix(), "gdb", "-q", "-batch", "-p", str(pid), "-ex", "info threads"], env=env, timeout=120
            )
            gnum = next(
                (
                    re.sub(r"\*", "", x).split()[0]
                    for x in thr.splitlines()
                    if f"(LWP {tid})" in x and re.match(r"^[* ]*[0-9]+ +Thread", x)
                ),
                "",
            )
            _rc, bt, _ = lc.capture(
                [*lc.sudo_prefix(), "gdb", "-q", "-batch", "-p", str(pid), "-ex", f"thread {gnum}", "-ex", "bt 16"],
                env=env,
                timeout=120,
            )
            frames = [x for x in bt.splitlines() if x.startswith("#")]
            (out / f"{mode}_bt_{tid}.txt").write_text("\n".join(frames))
            lc.log(f"   thread {tid} (gdb #{gnum}) stack:")
            for x in frames:
                lc.log(f"     {x}"[:170])
        rc, hung = waits.wait_or_kill(w, RUN_LIMIT_S)
        for x in lc.read(out / f"{mode}.log").splitlines():
            if "EVWAIT" in x:
                lc.log(f"   {x}")
        lc.log(f"== {mode} end rc={rc} hung={hung}")
        lc.rm(tmp / "t", pdata)
    lc.rm(tmp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

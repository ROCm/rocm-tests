# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""A site counter daemon next to users' counter jobs on the whole node (node side). Spec: bin (pmc_fixed), gpus,
waves, tools (the area's src/ with sum_device_counter.py), runs (2).

Modes per run: plain (daemon + unprofiled users), pmc (daemon + users under rocprofv3 --pmc SQ_WAVES GRBM_COUNT),
pmc_alone (users under --pmc, no daemon: the control for the users' values). The daemon is one root rocprof-sys
device-counter session (ROCPROFSYS_GPU_PERF_COUNTERS=SQ_WAVES) over every GPU around `pmc_fixed a 0 1 <barrier> 90`;
each user is `pmc_fixed b 4000 20000` on its own GPU. Result per mode and run: daemon exit code and total, users that
failed, expected waves, users' dispatches and those off the fixed wave count; for the pmc mode the console lines naming
a counter conflict and other warning lines; the first SDK performance-level warning line in any console.
"""

from __future__ import annotations

import csv
import glob
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

SYSENV = {
    "ROCPROFSYS_TRACE": "0",
    "ROCPROFSYS_PROFILE": "0",
    "ROCPROFSYS_USE_SAMPLING": "0",
    "ROCPROFSYS_USE_ROCPD": "1",
    "ROCPROFSYS_USE_PROCESS_SAMPLING": "1",
    "ROCPROFSYS_PROCESS_SAMPLING_FREQ": "100",
    "ROCPROFSYS_ROCM_DOMAINS": "marker_api",
    "ROCPROFSYS_GPU_PERF_COUNTERS": "SQ_WAVES",
}
CONFLICT = re.compile(
    r"profiler attached|inaccurate|could not be locked|failed to (un)?lock|another (process|session|"
    r"profiler)|conflict|device lock|already (in use|locked)|EBUSY",
    re.I,
)
WARN = re.compile(r"^[WEF]\d{4} |\[rocprofv3\] Warning|warning:", re.I)
PL_WARN = re.compile(r"power_dpm_force_performance_level(=| for Agent)|Setting GPU performance level for PMC")


def user_counts(d: str, waves: float) -> tuple:
    vals = []
    for f in glob.glob(f"{d}/**/*counter_collection.csv", recursive=True)[:1]:
        with open(f, newline="", errors="replace") as fh:
            vals = [
                float(r["Counter_Value"])
                for r in csv.DictReader(fh)
                if r["Counter_Name"] == "SQ_WAVES" and "fixed_waves<1>" in r["Kernel_Name"]
            ]
    return len(vals), sum(1 for v in vals if v == waves)


def daemon_total(tools: str, d: str):
    r = subprocess.run(
        [sys.executable, f"{tools}/sum_device_counter.py", d, "SQ_WAVES"], capture_output=True, text=True, timeout=600
    )
    m = re.findall(r"total=(-?[0-9]+)", r.stdout)
    return int(m[-1]) if m else None


def one(s: dict, mode: str, r: int) -> dict:
    w, gl = s["work"], s["gpus"]
    d = f"{w}/dcn_{mode}_r{r}"
    n.drop(d)
    os.makedirs(d)
    bar = f"{d}/barrier"
    pd = None
    if mode != "pmc_alone":
        cmd, env = n.as_root(
            ["rocprof-sys-run", "--", s["bin"], "a", "0", "1", bar, "90"],
            {**SYSENV, "ROCR_VISIBLE_DEVICES": ",".join(gl), "ROCPROFSYS_OUTPUT_PATH": f"{d}/sys"},
        )
        pd = n.start(cmd, f"{d}/daemon.log", env=env)
        n.wait_for(f"{d}/daemon.log", r"^READY", 90, pd)
        open(bar, "w").close()
        time.sleep(3)
    users = []
    for g in gl:
        pre = (
            []
            if mode == "plain"
            else [
                s["rocprofv3"],
                "--pmc",
                "SQ_WAVES",
                "GRBM_COUNT",
                "--output-format",
                "csv",
                "-d",
                f"{d}/user{g}",
                "-o",
                "run",
                "--",
            ]
        )
        users.append(
            n.start([*pre, s["bin"], "b", "4000", "20000"], f"{d}/user{g}.log", env={"ROCR_VISIBLE_DEVICES": g})
        )
    failed = sum(1 for p in users if n.wait(p, 1800) != 0)
    res = {
        "mode": mode,
        "run": r,
        "users_failed": failed,
        "daemon_rc": 0,
        "total": None,
        "expected_waves": len(gl) * 4000 * int(s["waves"]),
        "user_dispatches": 0,
        "user_wrong_dispatches": 0,
    }
    if pd is not None:
        res["daemon_rc"] = n.wait(pd, 600)
        n.chown_back(d)
        res["total"] = daemon_total(s["tools"], f"{d}/sys")
    if mode != "plain":
        for g in gl:
            seen, exact = user_counts(f"{d}/user{g}", float(s["waves"]))
            res["user_dispatches"] += seen
            res["user_wrong_dispatches"] += seen - exact
    logs = glob.glob(f"{d}/daemon.log") + glob.glob(f"{d}/user*.log")
    text = {f: n.read(f) for f in logs}
    res["conflict_lines"] = sum(1 for t in text.values() for x in t.splitlines() if CONFLICT.search(x))
    res["warning_lines"] = sum(1 for t in text.values() for x in t.splitlines() if WARN.search(x))
    for f, t in sorted(text.items()):
        for i, x in enumerate(t.splitlines(), 1):
            if PL_WARN.search(x) and "pl_warning" not in res:
                m = re.search(r"power_dpm_force_performance_level='([^']*)'", x)
                res["pl_warning"] = [
                    f"{os.path.basename(os.path.dirname(f))}/{os.path.basename(f)}",
                    i,
                    m.group(1) if m else "unknown",
                    x.strip()[:300],
                ]
    n.log(f"dcnode {mode} run{r}: " + " ".join(f"{k}={v}" for k, v in res.items() if k != "pl_warning"))
    n.drop(f"{d}/sys", *[f"{d}/user{g}" for g in gl])
    return res


def main() -> None:
    s = n.spec()
    end = time.monotonic() + 30
    while n.kfd_sysfs_pids() and time.monotonic() < end:
        time.sleep(1)
    if n.kfd_sysfs_pids():
        n.emit({"idle_wait_left": n.kfd_sysfs_pids()})
        return
    rows = [one(s, m, r) for r in range(1, int(s.get("runs", 2)) + 1) for m in ("plain", "pmc", "pmc_alone")]
    n.emit({"rows": rows})


if __name__ == "__main__":
    main()

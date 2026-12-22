# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Queue state after profiling (node side). Spec: attach_target, pmc_fixed, waves (fixed SQ_WAVES per dispatch),
num_xcc.

An attach-ready target's MQDs (KFD debugfs mqds, read as root) before and after rocprofv3 attaches as root with --pmc
SQ_WAVES for 5 s, and a second target's before and after a PC-sampling attach (rocprofv3 re-attaches to a process only
with the options of its first attach). An observer runs 300 fixed-size dispatches under --pmc SQ_WAVES on the same GPU
before the first attach and after the --pmc detach. Each target's MQDs are read twice 2 s apart before its attach;
fields that differ between those two reads change on their own and are left out of the comparison (listed). Result:
queue counts (-1: mqds not readable), whether each target was alive at each read (with its exit code and console tail
when it died), the gfx9 MQD settings that changed per target, the observer's off-value dispatches and exit codes, the
attach sessions' exit codes and console tails, counter rows, PC samples and unreadable files.
"""

from __future__ import annotations

import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

# gfx9 struct v9_mqd dword indices (v9_structs.h) of settings a profiler may change. On multi-XCC GPUs dwords 39-42 are
# runtime state (compute_current_logic_xcc_id and others), not the se4-se7 masks.
FIELDS = {
    "compute_pipelinestat_enable": 11,
    "compute_perfcount_enable": 12,
    "compute_resource_limits": 22,
    "static_thread_mgmt_se0": 23,
    "se1": 24,
    "se2": 26,
    "se3": 27,
    "se4": 39,
    "se5": 40,
    "se6": 41,
    "se7": 42,
}
PCS = [
    "--pc-sampling-beta-enabled",
    "--pc-sampling-unit",
    "time",
    "--pc-sampling-method",
    "host_trap",
    "--pc-sampling-interval",
    "1000",
]


def snap(w: str, pid: int, tag: str) -> int:
    """Queues of pid in KFD debugfs mqds (its lines saved to <tag>.txt); -1 when mqds could not be read."""
    r = n.privileged.run_as_root(["cat", "/sys/kernel/debug/kfd/mqds"], timeout=120)
    text = r.stdout
    if r.returncode != 0 or not text.strip():
        return -1
    keep, cur = [], False
    for line in text.splitlines():
        if line.startswith("Process "):
            cur = line.split()[1:2] == [str(pid)]
        if cur:
            keep.append(line)
    with open(f"{w}/{tag}.txt", "w") as fh:
        fh.write("\n".join(keep) + "\n")
    return sum(1 for x in keep if "queue on device" in x)


def fields(path: str, fmap: dict) -> dict:
    q, words = -1, {}
    for line in n.read(path).splitlines():
        if "queue on device" in line:
            q += 1
        m = re.match(r"\s+([0-9a-f]{8}): (.*)", line)
        if m and q >= 0:
            base = int(m.group(1), 16) // 4
            for i, word in enumerate(m.group(2).split()):
                words[(q, base + i)] = word
    return {(qq, name): words.get((qq, i)) for (qq, _) in words for name, i in fmap.items()}


def changed(w: str, before: str, after: str, fmap: dict, skip=()) -> str:
    b, a = fields(f"{w}/{before}.txt", fmap), fields(f"{w}/{after}.txt", fmap)
    out = [
        f"q{q}.{nm}:{b[(q, nm)]}->{a.get((q, nm))}"
        for (q, nm) in sorted(b)
        if (q, nm) not in skip and a.get((q, nm)) not in (None, b[(q, nm)])
    ]
    return ";".join(out) or "none"


def self_changing(w: str, first: str, second: str, fmap: dict) -> set:
    """(queue, field) pairs that differ between two snapshots taken without any profiler (runtime state)."""
    b, a = fields(f"{w}/{first}.txt", fmap), fields(f"{w}/{second}.txt", fmap)
    return {k for k in b if a.get(k) is not None and a[k] != b[k]}


def label(pairs) -> str:
    return ";".join(f"q{q}.{nm}" for q, nm in sorted(pairs)) or "none"


def observer(s: dict, w: str, tag: str) -> tuple:
    d = f"{w}/obs_{tag}"
    n.drop(d)
    rc = n.run(
        [
            s["rocprofv3"],
            "--pmc",
            "SQ_WAVES",
            "-f",
            "csv",
            "-d",
            d,
            "-o",
            "run",
            "--",
            s["pmc_fixed"],
            "a",
            "300",
            "2000",
        ],
        f"{w}/obs_{tag}.log",
        120,
    )
    c = n.counter(d, "SQ_WAVES", "fixed_waves<0>")
    nn = c.get("n", 0)
    return nn - (c.get("mode_n", 0) if c.get("mode") == float(s["waves"]) else 0), nn, rc


def target(s: dict, w: str, log_name: str):
    lg = f"{w}/{log_name}"
    t = n.start([s["attach_target"], "120", "200"], lg, env={"ROCP_TOOL_ATTACH": "1"})
    n.wait_for(lg, r"^STEP", 60, t)
    time.sleep(3)
    return t


def attach(s: dict, w: str, pid: int, opts: list, tag: str) -> dict:
    cmd, env = n.as_root(
        [
            "timeout",
            "60",
            s["rocprofv3"],
            "--attach",
            str(pid),
            "--attach-duration-msec",
            "5000",
            *opts,
            "-d",
            f"{w}/{tag}",
            "-o",
            "run",
        ]
    )
    rc = n.run(cmd, f"{w}/{tag}.log", 120, env=env)
    return {"rc": rc, "tail": n.read(f"{w}/{tag}.log")[-2000:]}


def main() -> None:
    s = n.spec()
    w = s["work"]
    fmap = dict(FIELDS)
    if int(s.get("num_xcc") or 1) > 1:
        for k in ("se4", "se5", "se6", "se7"):
            del fmap[k]
    t = target(s, w, "target.log")
    out = {"n0": snap(w, t.pid, "before1"), "target_alive": t.poll() is None}
    time.sleep(2)
    snap(w, t.pid, "before2")
    if out["n0"] <= 0 or not out["target_alive"]:
        out["target_rc"] = n.wait(t, 1)
        out["target_tail"] = n.read(f"{w}/target.log")[-2000:]
        n.emit(out)
        return
    out["ob_w"], out["ob_n"], out["ob_rc"] = observer(s, w, "before")
    out["attach_pmc"] = attach(s, w, t.pid, ["--pmc", "SQ_WAVES"], "pmc")
    time.sleep(2)
    out["n1"] = snap(w, t.pid, "after_pmc")
    out["target_alive_pmc"] = t.poll() is None
    out["oa_w"], out["oa_n"], out["oa_rc"] = observer(s, w, "after_pmc")
    if not out["target_alive_pmc"]:
        out["target_rc"] = n.wait(t, 1)
        out["target_tail"] = n.read(f"{w}/target.log")[-2000:]
    n.wait(t, 1)
    t = target(s, w, "target_pcs.log")
    out["n0p"] = snap(w, t.pid, "before_pcs")
    out["target_alive_p"] = t.poll() is None
    time.sleep(2)
    snap(w, t.pid, "before_pcs2")
    if out["n0p"] <= 0 or not out["target_alive_p"]:
        out["target_rc_p"] = n.wait(t, 1)
        out["target_tail_p"] = n.read(f"{w}/target_pcs.log")[-2000:]
        n.emit(out)
        return
    out["attach_pcs"] = attach(s, w, t.pid, PCS, "pcs")
    time.sleep(2)
    out["n2"] = snap(w, t.pid, "after_pcs")
    out["target_alive_pcs"] = t.poll() is None
    if not out["target_alive_pcs"]:
        out["target_rc_p"] = n.wait(t, 1)
        out["target_tail_p"] = n.read(f"{w}/target_pcs.log")[-2000:]
    n.wait(t, 1)
    n.chown_back(f"{w}/pmc", f"{w}/pcs")
    rp, rs = n.records(f"{w}/pmc"), n.records(f"{w}/pcs")
    rp, rs = rp.get("rocpd", rp.get("csv", {})), rs.get("rocpd", rs.get("csv", {}))
    out["pmc_rows"] = rp.get("counter_rows", 0)
    out["pcs_samples"] = rs.get("pc_sample", 0)
    out["pmc_unreadable"] = rp.get("unreadable", 0)
    out["pcs_unreadable"] = rs.get("unreadable", 0)
    skip1 = self_changing(w, "before1", "before2", fmap)
    skip2 = self_changing(w, "before_pcs", "before_pcs2", fmap)
    out["self_changing_pmc"], out["self_changing_pcs"] = label(skip1), label(skip2)
    out["d1"] = changed(w, "before1", "after_pmc", fmap, skip1)
    out["d2"] = changed(w, "before_pcs", "after_pcs", fmap, skip2)
    n.log(str({k: v for k, v in out.items() if not isinstance(v, dict) and "tail" not in k}))
    n.drop(f"{w}/pmc", f"{w}/pcs", f"{w}/obs_before", f"{w}/obs_after_pmc")
    n.emit(out)


if __name__ == "__main__":
    main()

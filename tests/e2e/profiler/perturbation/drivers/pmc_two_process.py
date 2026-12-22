# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Per-dispatch counters in two processes at once (node side). Spec: bin (pmc_fixed), disp, spin, restored (the
restored-waves counter or ''), num_xcc, gpus (ROCr indices; a second one adds the two-GPU pair).

pmc_fixed launches `disp` kernels of a fixed size after a barrier file appears; each process runs under
rocprofv3 --pmc SQ_WAVES [restored] -f csv. Runs: solo (one process), pair_same_gpu, pair_two_gpus (when a second GPU
is given). Result: per run the SQ_WAVES summary of each process, exit codes and conflict-like console lines, and for
the same-GPU pair the per-dispatch comparison with the solo value (restored waves of a preempted dispatch explain it).
"""

from __future__ import annotations

import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _node as n

MSG = re.compile(r"inaccurate|conflict|busy|already", re.I)


def one(s: dict, tag: str, ga: str, gb: str | None) -> dict:
    d = os.path.join(s["work"], tag)
    bar = d + ".barrier"
    n.drop(d, bar)
    os.makedirs(d)
    pmc = [s["rocprofv3"], "--pmc", "SQ_WAVES", *([s["restored"]] if s["restored"] else []), "-f", "csv"]
    procs = {}
    for who, g in (("a", ga), ("b", gb)):
        if g is None:
            continue
        cmd = [*pmc, "-d", f"{d}/{who}", "-o", "run", "--", s["bin"], who, s["disp"], s["spin"], bar]
        procs[who] = n.start(cmd, f"{d}/{who}.log", env={"ROCR_VISIBLE_DEVICES": g})
    end = time.monotonic() + 60
    while time.monotonic() < end:
        if sum(len(re.findall(r"^READY", n.read(f"{d}/{w}.log"), re.M)) for w in procs) >= len(procs):
            break
        time.sleep(0.1)
    open(bar, "w").close()
    rcs = {w: n.wait(p, 900) for w, p in procs.items()}
    msgs = sum(len(MSG.findall(n.read(f"{d}/{w}.log"))) for w in procs)
    res = {"rc": rcs, "msgs": msgs, "tail": {}, "ready": {}}
    for i, w in enumerate(procs):
        res[w] = n.counter(f"{d}/{w}", "SQ_WAVES", f"fixed_waves<{i}>")
        text = n.read(f"{d}/{w}.log")
        res["tail"][w] = text[-2000:]
        res["ready"][w] = bool(re.search(r"^READY", text, re.M))
    n.log(f"{tag}: { {k: v for k, v in res.items() if k != 'tail'} }")
    return res


def restored(d: str, name: str, rname: str, kernel: str, ref: float, nxcc: int) -> dict:
    """Per-dispatch check against the solo value: a different value is 'explained' when name - restored = ref with
    restored > 0 (a preempted dispatch counts its restored waves again); 'xcc_share' counts unexplained values that
    are whole multiples of one XCC's share."""
    share = ref / max(1, nxcc)
    res = {"n": 0, "wrong": 0, "explained": 0, "unexplained": 0, "xcc_share": 0, "unexplained_values": []}
    for vals in n.per_dispatch(d, (name, rname), kernel).values():
        if name not in vals:
            continue
        res["n"] += 1
        v, rs = vals[name], vals.get(rname, 0.0)
        if v == ref:
            continue
        res["wrong"] += 1
        if rs > 0 and v - rs == ref:
            res["explained"] += 1
            continue
        res["unexplained"] += 1
        res["xcc_share"] += int(share > 0 and v % share == 0)
        if len(res["unexplained_values"]) < 8:
            res["unexplained_values"].append(v)
    return res


def main() -> None:
    s = n.spec()
    s["disp"], s["spin"] = str(s.get("disp", 2000)), str(s.get("spin", 20000))
    g = s["gpus"]
    out = {"solo": one(s, "solo", g[0], None)}
    ref = out["solo"].get("a", {}).get("mode")
    if ref is not None:
        out["pair"] = one(s, "pair_same_gpu", g[0], g[0])
        rname = s["restored"] or "SQ_WAVES_RESTORED"
        p = os.path.join(s["work"], "pair_same_gpu")
        out["pair_a"] = restored(f"{p}/a", "SQ_WAVES", rname, "fixed_waves<0>", ref, int(s.get("num_xcc") or 1))
        out["pair_b"] = restored(f"{p}/b", "SQ_WAVES", rname, "fixed_waves<1>", ref, int(s.get("num_xcc") or 1))
        if len(g) > 1 and g[1] != g[0]:
            out["two_gpus"] = one(s, "pair_two_gpus", g[0], g[1])
    for t in ("solo", "pair_same_gpu", "pair_two_gpus"):
        n.drop(os.path.join(s["work"], t, "a"), os.path.join(s["work"], t, "b"))
    n.emit(out)


if __name__ == "__main__":
    main()

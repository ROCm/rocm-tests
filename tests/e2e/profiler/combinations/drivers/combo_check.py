#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Check a rocprofv3 CSV output directory of combo_mgpu against the program's known counts.

  combo_check.py <out dir> '<expectations json>'

Expectations (all optional): gpus (visible GPUs), dispatches (kernel-trace dispatches per GPU), copies (per GPU),
markers (combo_gpu ranges in total), launches (HIP launch API calls in total), pmc (dispatches with counters per GPU),
waves (SQ_WAVES of every dispatch), att_gpus (node-order GPUs that must have thread-trace outputs; all others none),
att_outputs (outputs per traced GPU), att_kernels (kernel letters the outputs may hold), att_device (1: outputs are
named by trace id, not dispatch id, so only the number of traced agents is checked), pcs (1: PC samples on every GPU),
spm (1: SPM output present), rocpd (1: the rocpd database holds the same kernel count).

GPU numbering: agent_info.csv lists every GPU of the node with its KFD node id, also the hidden ones; the node-order
index (the number ROCR_VISIBLE_DEVICES and --att-gpu-index use) is the position among GPU node ids sorted. The kernel
trace's Agent_Id is "Agent <node id>". Prints key=value evidence and bad=<failed checks, comma separated or ->.
"""

import collections
import csv
import glob
import json
import os
import re
import sqlite3
import sys

SHORT = {
    "alpha_kernel": "A",
    "alpha_kernel_v2": "V",
    "beta_kernel": "B",
    "gamma_kernel<1>": "G1",
    "gamma_kernel<2>": "G2",
    "omega_kernel": "O",
}


def short(name):
    n = re.sub(r"^void ", "", name).split("(")[0]
    return SHORT.get(n, n)


def rows(d, suffix):
    out = []
    for f in glob.glob(f"{d}/**/*{suffix}", recursive=True):
        with open(f) as fh:
            out += list(csv.DictReader(fh))
    return out


def main():  # noqa: C901 - one block per expectation, in the order of the docstring
    d, exp = sys.argv[1], json.loads(sys.argv[2])
    ev, bad = {}, []

    agents = rows(d, "agent_info.csv")
    gpu_nodes = sorted(int(a["Node_Id"]) for a in agents if a.get("Agent_Type", "").upper().startswith("GPU"))
    node_index = {n: i for i, n in enumerate(gpu_nodes)}
    ev["node_gpus"] = len(gpu_nodes)

    def gpu_of_agent(agent_id):
        m = re.search(r"(\d+)", agent_id or "")
        return node_index.get(int(m.group(1))) if m else None

    # every dispatch, including the runtime's own (memset and copy kernels); the checks count the program's kernels
    owner = {
        int(r["Dispatch_Id"]): (gpu_of_agent(r["Agent_Id"]), short(r["Kernel_Name"]))
        for r in rows(d, "kernel_trace.csv")
    }
    ours = set(SHORT.values())
    per_gpu = collections.Counter(g for g, k in owner.values() if k in ours)
    ev["kt_gpus"] = len(per_gpu)
    ev["kt_per_gpu"] = ",".join(f"{g}:{n}" for g, n in sorted(per_gpu.items())) or "-"
    if "dispatches" in exp and (len(per_gpu) != exp["gpus"] or any(n != exp["dispatches"] for n in per_gpu.values())):
        bad.append("kernel_trace_count")

    if "copies" in exp:
        n = len(rows(d, "memory_copy_trace.csv"))
        ev["copies"] = n
        if n != exp["copies"] * exp["gpus"]:
            bad.append("copy_count")
    if "markers" in exp:
        n = sum(1 for r in rows(d, "marker_api_trace.csv") if any("combo_gpu" in str(v) for v in r.values()))
        ev["marker_ranges"] = n
        if n != exp["markers"]:
            bad.append("marker_count")
    if "launches" in exp:
        n = sum(1 for r in rows(d, "hip_api_trace.csv") if "LaunchKernel" in r.get("Function", ""))
        ev["hip_launches"] = n
        if n != exp["launches"]:
            bad.append("hip_launch_count")

    if "pmc" in exp:
        cc = [r for r in rows(d, "counter_collection.csv") if short(r["Kernel_Name"]) in ours]
        waves = [r for r in cc if r["Counter_Name"] == "SQ_WAVES"]
        busy = [r for r in cc if r["Counter_Name"] == "GRBM_GUI_ACTIVE"]
        wg = collections.Counter(
            gpu_of_agent(r.get("Agent_Id")) if r.get("Agent_Id") else owner.get(int(r["Dispatch_Id"]), (None,))[0]
            for r in waves
        )
        wrong = sum(1 for r in waves if float(r["Counter_Value"]) != exp["waves"])
        ev["pmc_per_gpu"] = (
            ",".join(f"{g}:{n}" for g, n in sorted(wg.items(), key=lambda x: (x[0] is None, x[0]))) or "-"
        )
        ev["sq_waves_wrong"] = wrong
        ev["grbm_zero"] = sum(1 for r in busy if float(r["Counter_Value"]) <= 0)
        if len(wg) != exp["gpus"] or any(n != exp["pmc"] for n in wg.values()):
            bad.append("pmc_dispatch_count")
        if wrong or ev["grbm_zero"] or len(busy) != len(waves):
            bad.append("pmc_values")

    if "att_gpus" in exp and exp.get(
        "att_raw"
    ):  # no decoded instructions (--att-no-detail): raw .att files per dispatch
        dids = {
            int(m.group(1))
            for f in glob.glob(f"{d}/**/*.att", recursive=True)
            for m in [re.search(r"_shader_engine_\d+_(\d+)\.att$", f)]
            if m
        }
        dids = {x for x in dids if owner.get(x, (None, None))[1] in ours}
        by_gpu = collections.Counter(owner.get(x, (None,))[0] for x in dids)
        ev["att_dispatches_per_gpu"] = (
            ",".join(f"{g}:{n}" for g, n in sorted(by_gpu.items(), key=lambda x: (x[0] is None, x[0]))) or "-"
        )
        if set(by_gpu) != set(exp["att_gpus"]) or any(n != exp.get("att_outputs", 6) for n in by_gpu.values()):
            bad.append("att_gpu_selection")
    elif "att_gpus" in exp:
        outs = {}
        for f in glob.glob(f"{d}/**/stats_ui_output_agent_*_dispatch_*.csv", recursive=True):
            m = re.search(r"_agent_(\d+)_dispatch_(\d+)\.csv$", f)
            if not exp.get("att_device") and owner.get(int(m.group(2)), (None, None))[1] not in ours:
                continue  # first launches of the runtime's memset and copy kernels
            kernels, take = collections.Counter(), False
            with open(f) as fh:
                att_rows = list(csv.DictReader(fh))
            for r in att_rows:
                if r["Instruction"].startswith("; "):
                    cur, take = short(r["Source"]), True
                elif take:
                    kernels[cur] += int(r["Hitcount"])
                    take = False
            outs[(m.group(1), int(m.group(2)))] = kernels
        ev["att_outputs"] = len(outs)
        want = set(exp["att_gpus"])
        if exp.get("att_device"):
            handles = {h for h, _ in outs}
            seen = set().union(*[set(k) for k in outs.values()]) if outs else set()
            ev["att_agents"] = len(handles)
            ev["att_kernels"] = "".join(sorted(seen)) or "-"
            if len(handles) != len(want):
                bad.append("att_agents")
            if not seen or not seen <= set(exp.get("att_kernels", SHORT.values())):
                bad.append("att_kernels")
        else:
            by_gpu = collections.defaultdict(list)
            for (_h, did), k in outs.items():
                g, name = owner.get(did, (None, None))
                by_gpu[g].append((did, name, k))
            ev["att_per_gpu"] = (
                ",".join(f"{g}:{len(v)}" for g, v in sorted(by_gpu.items(), key=lambda x: (x[0] is None, x[0]))) or "-"
            )
            if set(by_gpu) != want:
                bad.append("att_gpu_selection")
            for g, v in by_gpu.items():
                if g in want and len(v) != exp.get("att_outputs", 6):
                    bad.append(f"att_outputs_gpu{g}")
                for did, name, k in v:
                    if list(k) != [name]:
                        bad.append(f"att_content_gpu{g}_d{did}")
                    if "att_kernels" in exp and name not in exp["att_kernels"]:
                        bad.append(f"att_kernel_gpu{g}_d{did}")

    if exp.get("pcs"):
        samples = rows(d, "pc_sampling_host_trap.csv") + rows(d, "pc_sampling_stochastic.csv")
        sg = collections.Counter(
            owner.get(int(r["Dispatch_Id"]), (None,))[0] for r in samples if r.get("Dispatch_Id", "").isdigit()
        )
        ev["pcs_samples"] = len(samples)
        ev["pcs_per_gpu"] = (
            ",".join(f"{g}:{n}" for g, n in sorted(sg.items(), key=lambda x: (x[0] is None, x[0]))) or "-"
        )
        if len([g for g in sg if g is not None]) != exp["gpus"]:
            bad.append("pcs_gpus")
    if exp.get("spm"):  # SPM samples in every requested format: CSV file(s) and the rocpd view spm_counters
        files = [f for f in glob.glob(f"{d}/**/*.csv", recursive=True) if "spm" in os.path.basename(f).lower()]
        ev["spm_csv_files"] = len(files)
        n = 0
        for db in glob.glob(f"{d}/**/*.db", recursive=True):
            con = sqlite3.connect(db)
            if con.execute("select count(*) from sqlite_master where name = 'spm_counters'").fetchone()[0]:
                n += con.execute("select count(*) from spm_counters").fetchone()[0]
        ev["spm_rocpd_values"] = n
        if not n:
            bad.append("spm_no_data")
        if not files:
            bad.append("spm_missing_in_csv")
    if exp.get("rocpd"):
        dbs = glob.glob(f"{d}/**/*.db", recursive=True)
        n = 0
        for db in dbs:
            con = sqlite3.connect(db)
            names = [r[0] for r in con.execute("select name from sqlite_master where type in ('table','view')")]
            table = (
                "kernels"
                if "kernels" in names
                else next((t for t in names if t.startswith("rocpd_kernel_dispatch")), None)
            )
            if table:
                q = f"select count(*) from {table}"  # nosec B608 - table name from the database schema
                n += con.execute(q).fetchone()[0]
        ev["rocpd_kernels"] = n
        if n < len(owner) or not n:
            bad.append("rocpd_kernel_count")

    print(" ".join(f"{k}={v}" for k, v in ev.items()) + f" bad={','.join(bad) or '-'}")


if __name__ == "__main__":
    main()

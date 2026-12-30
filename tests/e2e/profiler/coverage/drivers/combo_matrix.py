# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Which rocprofv3 options combine? Every pair of 24 features, and every feature in every output format, on feat_app,
node side.

  combo_matrix.py --rocm R --out O --gpu G --hw HW.json --app feat_app pairs|formats

Per run: exit code, wall time, records, first error, GPU interrupts added (/proc/interrupts, amdgpu lines) and new
kernel-log lines (``combo <name> fmt=<f> rc= wall_s= irq= dmesg_new= files[...] kernels[...] errors= done=``). Then the
classification against the features alone (``PAIRS: {...}`` / ``FORMATS: {...}`` and one line per CRASH, REFUSED, LOST):
a pair is OK when it exits 0 and keeps every record type both singles produced (at least their counts, kernel counts
equal unless a filter or window applies), REFUSED on a clean non-zero exit before the application finished, CRASH on a
signal exit or a non-zero exit after the application finished, LOST otherwise. In the formats run each feature's rocpd
run (the default format) is the reference and is judged for crashes too; a csv run is LOST when it has fewer kernels or
fewer records of a kind than rocpd (CSV_VS_ROCPD); json, pftrace and otf2 are checked for exit status and an output file
only (NOT_PARSED). PC sampling with --pmc in one process is
left out (counter collection re-enables clock gating, which can hang the GPU). SPM pairs and SPM in formats other than
csv and rocpd run only with ROCM_TEST_PROFILER_SPM_PAIRS=1 (one SPM session each). A thread-trace run that hit its time
limit or ended on a signal also prints its thread-trace fault evidence (``combo_att_signature <name> fmt=<f>
fault_addr=<kernel-log lines at the thread-trace address 0x700000000000 since the run started>
queue_sync_timeout=<0|1>``).
"""

from __future__ import annotations

import argparse
import collections
import os
from pathlib import Path
import re
import time

import labcommon as lc
from refusal import TIME_LIMIT_RCS, crashed
import rocprofv3_options as option_list

ATT_FAULT_ADDRESS = re.compile(r"page starting at address 0x0*700000000000\b")
QUEUE_SYNC_TIMEOUT = re.compile(r"Timeout while waiting for queue sync: \d+ kernels? still active")

PCS = "--pc-sampling-beta-enabled --pc-sampling-unit time --pc-sampling-method host_trap --pc-sampling-interval 1000"
NAMES = [
    "kt", "hip", "hsa", "marker", "copy", "alloc", "scratch", "kfd", "graph", "event", "rccl", "sys", "pmc", "pcs",
    "att", "spm", "period", "filter", "iter", "stats", "rename", "minout", "gbq", "psync",
]  # fmt: skip
FILTERING = {"filter", "iter", "att", "period"}  # change which kernels are recorded on purpose
BY_DESIGN = {"minout"}  # --minimum-output-data drops small outputs on purpose
VARIABLE = re.compile(r"^region:(HSA|KFD)|^rocpd_pmc_event$|^csv:.*(hsa_api|kfd)")  # counts that vary run to run
# PC-sample counts depend on timing: present and at least PLAUSIBLE_SHARE of the feature-alone count, not an exact
# minimum
PLAUSIBLE = re.compile(r"^pc_samples$|^csv:.*pc_sampling")
PLAUSIBLE_SHARE = 0.5
PARSED_FORMATS = {"csv", "rocpd"}
# each feature: its rocprofv3 option (catalog id of the shared option list, node_helper/rocprofv3_options.py) and the
# arguments this matrix gives it
OPTION = {
    "kt": ("kernel_trace", ""),
    "hip": ("hip_runtime_trace", ""),
    "hsa": ("hsa_trace", ""),
    "marker": ("marker_trace", ""),
    "copy": ("memory_copy_trace", ""),
    "alloc": ("memory_allocation_trace", ""),
    "scratch": ("scratch_memory_trace", ""),
    "kfd": ("kfd_trace", ""),
    "graph": ("hip_graph_trace", ""),
    "event": ("hip_event_trace", ""),
    "rccl": ("rccl_trace", ""),
    "sys": ("sys_trace", ""),
    "pmc": ("pmc", "SQ_WAVES"),
    "pcs": ("pcs_beta", PCS.split(" ", 1)[1]),
    "att": ("att", "--att-shader-engine-mask {se_all} --kernel-include-regex k_scratch"),
    "spm": ("spm_beta", "--spm SQ_WAVES --spm-sample-interval 8192 --spm-sample-interval-unit sclk_cycles"),
    "period": ("collection_period", "0:2000:0 --collection-period-unit msec"),
    "filter": ("include_regex", "k_compute"),
    "iter": ("iteration_range", "[1,[3-5]]"),
    "stats": ("stats", "--summary"),
    "rename": ("kernel_rename", ""),
    "minout": ("minimum_output_data", "1"),
    "gbq": ("group_by_queue", ""),
    "psync": ("process_sync", ""),
}


def features(se_all: str) -> dict[str, str]:
    """Option words of every feature in NAMES."""
    return {
        n: " ".join(x for x in (option_list.flag(OPTION[n][0]), OPTION[n][1].format(se_all=se_all)) if x) for n in NAMES
    }


def irq() -> int:
    s = 0
    for line in lc.read("/proc/interrupts").splitlines():
        if "amdgpu" in line:
            s += sum(int(x) for x in line.split()[1:] if x.isdigit())
    return s


def klog() -> tuple[list[str], bool]:
    """(kernel-log lines, readable): node_helper klog."""
    return lc.kernel_log.lines()


def kmark() -> float:
    return lc.kernel_log.mark() or 0.0


# ----------------------------------------------------------------------------------------------- classification
LINE = re.compile(
    r"combo (\S+) fmt=(\S+) rc=(-?\d+) wall_s=(\S+) irq=(-?\d+) dmesg_new=(-?\d+) files\[(.*?)\] "
    r"kernels\[(.*?)\] errors=(\d+)(?: first=(.*?))? done=(\w+)"
)


def parse(line: str) -> dict | None:
    m = LINE.match(line)
    if not m:
        return None
    name, fmt, rc, wall, irq_, dm, files, kern, nerr, first, done = m.groups()
    ev: collections.Counter = collections.Counter()
    for tok in files.split():
        if ":" not in tok:
            continue
        fname, val = tok.split(":", 1)
        if fname.endswith(".db"):
            for item in val.split(","):
                if "=" not in item:
                    continue
                k, v = item.split("=", 1)
                if k == "regions":
                    for cv in v.split("/"):
                        if ":" in cv:
                            c, n = cv.rsplit(":", 1)
                            ev["region:" + re.sub(r"_EXT$|_API$", "", c)] += int(n)
                elif v.isdigit():
                    ev[k] += int(v)
        elif fname.endswith(".csv"):
            n = re.match(r"(\d+)", val)
            ev["csv:" + re.sub(r"\d+", "N", fname)] += int(n.group(1)) if n else 0
        else:
            kind = re.sub(r"[_\d]+", "_", fname.rsplit(".", 1)[-1] if "." in fname else fname)
            ev["file:" + kind] += 1
    kernels = sum(int(v) for v in re.findall(r"=(\d+)", kern))
    return {
        "name": name,
        "fmt": fmt,
        "rc": int(rc),
        "wall": float(wall),
        "irq": int(irq_),
        "dmesg": int(dm),
        "ev": ev,
        "kernels": kernels,
        "nerr": int(nerr),
        "first": first or "",
        "done": done == "True",
    }


def outcome(r: dict) -> str | None:
    """CRASH: a signal exit or a time limit (node_helper refusal.py), or a non-zero exit after the program finished;
    REFUSED: any other non-zero exit before the program finished."""
    if crashed(r["rc"]) or r["rc"] in TIME_LIMIT_RCS or (r["rc"] != 0 and r["done"]):
        return "CRASH"
    if r["rc"] != 0:
        return "REFUSED"
    return None


def pair_lost(r: dict, a: str, b: str, single: dict) -> list[str]:  # noqa: C901 - one rule per record kind
    lost = []
    for s in (a, b):
        if s not in single or outcome(single[s]):
            continue
        for k, v in single[s]["ev"].items():
            if v <= 0:
                continue
            got = r["ev"].get(k, 0)
            if k.startswith("file:") or VARIABLE.search(k):
                if got == 0:
                    lost.append(f"{s}:{k}" + ("" if k.startswith("file:") else " missing"))
            elif PLAUSIBLE.search(k):
                if got == 0:
                    lost.append(f"{s}:{k} missing")
                elif got < PLAUSIBLE_SHARE * v and not ({a, b} & FILTERING):
                    lost.append(f"{s}:{k} {got}<{PLAUSIBLE_SHARE}x{v}")
            elif got < v and not ({a, b} & FILTERING):
                lost.append(f"{s}:{k} {got}<{v}")
            elif got == 0:
                lost.append(f"{s}:{k} missing")
        sk = single[s]["kernels"]
        if sk and r["kernels"] < sk and not ({a, b} & FILTERING):
            lost.append(f"{s}:kernels {r['kernels']}<{sk}")
    return lost


# csv record kinds against the same feature's rocpd run: (kind, csv key, rocpd keys, rule); "count": at least the
# rocpd count, "present": some rows when rocpd has some (counts that vary run to run), "plausible": the PC-sample share
CSV_VS_ROCPD = (
    ("memory_copy", r"^csv:memory_copy_trace\.csv$", r"^memory_copies$", "count"),
    ("marker", r"^csv:marker_api_trace\.csv$", r"^region:MARKER", "count"),
    ("memory_allocation", r"^csv:memory_allocation_trace\.csv$", r"^memory_allocations$", "present"),
    ("scratch_memory", r"^csv:scratch_memory_trace\.csv$", r"^scratch_memory$", "present"),
    ("hip_api", r"^csv:hip_api_trace\.csv$", r"^region:HIP", "present"),
    ("hsa_api", r"^csv:hsa_api_trace\.csv$", r"^region:HSA", "present"),
    ("pc_sample", r"^csv:.*pc_sampling", r"^pc_samples$", "plausible"),
)


# record kinds that rocpd also files under another feature's table (a scratch-memory run's allocation rows):
# compared only for the features that ask for them
KIND_FEATURES = {"memory_allocation": {"alloc", "sys"}}


def format_lost(r: dict, ref: dict) -> list[str]:
    """Records a csv run lost against the feature's rocpd run: kernels (not for counter-only csv output, which has no
    kernel trace) and each record kind of CSV_VS_ROCPD."""
    lost = []
    if ref["kernels"] and r["kernels"] < ref["kernels"] and "csv:counter_collection.csv" not in r["ev"]:
        lost.append(f"kernels {r['kernels']}<{ref['kernels']}")
    feature = r.get("name", "").split("@")[0]
    for kind, ck, dk, rule in CSV_VS_ROCPD:
        if kind in KIND_FEATURES and feature not in KIND_FEATURES[kind]:
            continue
        want = sum(v for k, v in ref["ev"].items() if re.search(dk, k))
        if want <= 0:
            continue
        got = sum(v for k, v in r["ev"].items() if re.search(ck, k))
        if got == 0:
            lost.append(f"{kind} 0<{want}")
        elif rule == "count" and got < want:
            lost.append(f"{kind} {got}<{want}")
        elif rule == "plausible" and got < PLAUSIBLE_SHARE * want:
            lost.append(f"{kind} {got}<{PLAUSIBLE_SHARE}x{want}")
    return lost


def classify(lines: list[str]) -> None:  # noqa: C901 - one pass per outcome kind
    rows = [p for p in (parse(x) for x in lines) if p]
    single = {r["name"].split("@")[0]: r for r in rows if r["fmt"] == "rocpd"}
    res: dict = collections.defaultdict(list)
    for r in rows:
        if "+" not in r["name"]:
            continue
        a, b = r["name"].split("+")
        o = outcome(r)
        if o is None:
            lost = pair_lost(r, a, b, single)
            o = ("BY_DESIGN" if {a, b} & BY_DESIGN else "LOST") if lost else "OK"
            r["lost"] = lost
        res[o].append(r)
    fmt_res: dict = collections.defaultdict(list)
    # the formats run: every feature in every format; its rocpd runs (the default format) are the references and are
    # judged too (a crash there is a CRASH of that format)
    formats_run = any("@" in r["name"] and r["fmt"] != "rocpd" for r in rows)
    for r in rows:
        if "@" not in r["name"] or (r["fmt"] == "rocpd" and not formats_run):
            continue
        a = r["name"].split("@")[0]
        o = outcome(r)
        if o is None:
            ref = single.get(a)
            o = "OK"
            lost = format_lost(r, ref) if ref and not outcome(ref) and r["fmt"] == "csv" else []
            if r["fmt"] == "rocpd":
                pass
            elif r["fmt"] not in PARSED_FORMATS:
                # kernel records go to every format: a run whose rocpd reference has some must write a file
                o = "NOT_PARSED"
                if not r["ev"] and ref and not outcome(ref) and ref["kernels"] and a not in BY_DESIGN:
                    o, r["lost"] = "LOST", ["no_output_file"]
            elif lost:
                o, r["lost"] = "LOST", lost
            elif r["nerr"]:
                o, r["lost"] = "WARN", [r["first"][:120]]
        fmt_res[o].append(r)
    lc.log(f"PAIRS: { {k: len(v) for k, v in res.items()} }")
    for o in ("CRASH", "REFUSED", "LOST", "BY_DESIGN"):
        for r in res.get(o, []):
            detail = ("; ".join(r.get("lost", []))[:200]) or r["first"][:200]
            lc.log(f"  {o:7} {r['name']:16} rc={r['rc']} wall={r['wall']} {detail}")
    lc.log(f"FORMATS: { {k: len(v) for k, v in fmt_res.items()} }")
    for o in ("CRASH", "REFUSED", "LOST", "WARN"):
        for r in fmt_res.get(o, []):
            detail = ("; ".join(r.get("lost", []))[:160]) or r["first"][:160]
            lc.log(f"  {o:7} {r['name']:16} rc={r['rc']} {detail}")
    for r in rows:
        if r["fmt"] == "rocpd" and outcome(r):
            lc.log(f"  SINGLE  {r['name']:16} rc={r['rc']} {r['first'][:160]}")
    for r in sorted((r for r in rows if r["dmesg"] > 0), key=lambda r: -r["dmesg"])[:8]:
        lc.log(f"  DMESG   {r['name']:16} new_lines={r['dmesg']}")


# ----------------------------------------------------------------------------------------------- runs
def main() -> int:  # noqa: C901 - the pairs and formats loops with their skips
    ap = argparse.ArgumentParser()
    ap.add_argument("--rocm", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--hw")
    ap.add_argument("--app", required=True)
    ap.add_argument("what", nargs="?", default="both")
    a = ap.parse_args()
    hw = lc.Hw(a.hw)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not os.access(a.app, os.X_OK):
        lc.log(f"LAB_INFRA_ERROR missing_binary={a.app}")
        return 1
    env = lc.base_env(a.rocm, a.gpu)
    v3 = f"{a.rocm}/bin/rocprofv3"
    f = features(hw.se_all)
    spm_pairs = os.environ.get("ROCM_TEST_PROFILER_SPM_PAIRS") == "1"
    readable = klog()[1]
    printed: list[str] = []

    def run(name: str, fmt: str, opts: str) -> None:
        u = hw.unsupported(opts)
        if u:
            lc.log(f"combo {name} fmt={fmt} skipped=unsupported({u})")
            return
        d = lc.fresh_dir(out / name)
        fo = ["-f", fmt] if fmt != "-" else []
        i0, k0, t0 = irq(), (kmark() if readable else 0.0), time.time()
        rc = lc.run(
            [v3, *opts.split(), *fo, "-d", str(d / "out"), "-o", "run", "--", a.app],
            env=env,
            timeout=300,
            cwd=d,
            out=d / "app.log",
        )
        wall, i1 = time.time() - t0, irq()
        new_lines: list[str] = []
        if readable:
            lines, _ = klog()
            new_lines = [x for x in lines if (t := lc.kernel_log.stamp(x)) is not None and t > k0]
            k1 = len(new_lines)
        else:
            k1 = -1
        line = (
            f"combo {name} fmt={fmt} rc={rc} wall_s={wall:.1f} irq={i1 - i0} dmesg_new={k1} "
            f"{lc.feat_summary(d / 'out', d / 'app.log')}"
        )
        lc.log(line)
        printed.append(line)
        if "--att" in opts.split() and (crashed(rc) or rc in TIME_LIMIT_RCS):
            app = (d / "app.log").read_text(errors="replace") if (d / "app.log").exists() else ""
            fault = sum(1 for x in new_lines if ATT_FAULT_ADDRESS.search(x))
            sync = int(bool(QUEUE_SYNC_TIMEOUT.search(app)))
            lc.log(f"combo_att_signature {name} fmt={fmt} fault_addr={fault} queue_sync_timeout={sync}")
        if lc.spm_mode(opts):
            lc.spm_after()
        lc.drop_big(d / "out", 1 << 20, "*.att")

    if a.what != "formats":
        run("base", "-", "--kernel-trace")
        if a.what == "pairs":
            for x in NAMES:
                if x == "spm" and not spm_pairs:
                    continue
                run(f"{x}@rocpd", "rocpd", f[x])
        for i, x in enumerate(NAMES):
            for y in NAMES[i + 1 :]:
                if x == "pmc" and y == "pcs":
                    lc.log(f"combo {x}+{y} skipped (PC sampling with --pmc in one process can hang the GPU)")
                    continue
                if "spm" in (x, y) and not spm_pairs:
                    lc.log(f"combo {x}+{y} skipped (SPM pair: set ROCM_TEST_PROFILER_SPM_PAIRS=1)")
                    continue
                run(f"{x}+{y}", "-", f"{f[x]} {f[y]}")
    if a.what != "pairs":
        for x in NAMES:
            for fmt in ("csv", "json", "pftrace", "otf2", "rocpd"):
                if x == "spm" and fmt not in ("csv", "rocpd") and not spm_pairs:
                    lc.log(f"combo {x}@{fmt} skipped (SPM: csv and rocpd only, ROCM_TEST_PROFILER_SPM_PAIRS=1 for all)")
                    continue
                run(f"{x}@{fmt}", fmt, f[x])
    lc.log("combo_matrix done")
    classify(printed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

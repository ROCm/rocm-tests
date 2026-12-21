# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""rocprofv3 feature configurations on feat_app (known counts) in the environment under test (a framework container).

  python3 feat_matrix.py <out_dir> <feat_app> <config>...

Per configuration one line: "feat <name> rc=<rc> wall_s=<s> files[...] kernels[...] errors=<n> [first=...] done=<bool>
summary_bytes=<n|->", or "feat <name> skipped=unsupported(<feature>)" when the GPU under test lacks what it needs
(PROFILER_TEST_HW). Each run is limited to 600 s (SIGKILL, rc 137). After an SPM run the KFD process list is checked
for a stuck SPM session ("spm_leftover pids=[...]"; "spm_after unverified(...)" when the process states are not
readable). PROFILER_TEST_COUNTERS (JSON) names this GPU's equivalents of the family-specific counters.
SPM configurations take a session from the node's shared per-boot SPM budget first (node helper spm_budget.py, shared
by every profiler test; ROCM_TEST_PROFILER_SPM_MAX caps it): "spm_budget <config> ok|exhausted <n>/<max>
container_local=<0|1>"; without a session the configuration is skipped as "unsupported(spm_budget)" (a stuck SPM session
can leave a process in the driver until a reboot). A stuck session seen after an SPM run uses the budget up and stops
the later SPM configurations of this run.
"""

import collections
import contextlib
import csv
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import time

import _node_helper_path  # noqa: F401 - puts the node helper on sys.path
import spm_budget

RPV3 = os.environ.get("ROCPROFV3") or shutil.which("rocprofv3") or "rocprofv3"
KEEP = os.environ.get("ROCM_TEST_PROFILER_KEEP_OUTPUTS") == "1"
INIT_PIDNS_INO = 4026531836


def hw():
    try:
        return json.loads(os.environ.get("PROFILER_TEST_HW", "{}"))
    except ValueError:
        return {}


def counter(name):
    try:
        return json.loads(os.environ.get("PROFILER_TEST_COUNTERS", "{}")).get(name, name) or name
    except ValueError:
        return name


PCS = "--pc-sampling-beta-enabled --pc-sampling-unit time --pc-sampling-method host_trap"
SPM = (
    "--spm-beta-enabled --spm SQ_WAVES SQ_BUSY_CYCLES --spm-sample-interval 8192 --spm-sample-interval-unit sclk_cycles"
)


def configs():
    """{name: (rocprofv3 options, extra environment)} of every configuration this driver knows."""
    se_all = "0x%x" % ((1 << max(1, int(hw().get("se_count") or 32))) - 1)
    return {
        "kt": ("--kernel-trace", ""),
        "hip": ("--hip-trace", ""),
        "hsa": ("--hsa-trace", ""),
        "marker": ("--marker-trace", ""),
        "copy": ("--memory-copy-trace", ""),
        "alloc": ("--memory-allocation-trace", ""),
        "scratch": ("--kernel-trace --scratch-memory-trace", ""),
        "kfd_pages_xnack": ("--kfd-page-migration-trace --kfd-page-mapping-trace", "HSA_XNACK=1"),
        "sys": ("--sys-trace", ""),
        "stats": (
            "--kernel-trace --memory-copy-trace --stats --summary --summary-per-domain --summary-output-file SUMMARY",
            "",
        ),
        "iter_range": ("--pmc SQ_WAVES --kernel-iteration-range [1,[3-5]]", ""),
        "include": ("--pmc SQ_WAVES --kernel-include-regex k_graph", ""),
        "pmc": ("--pmc SQ_WAVES GRBM_COUNT", ""),
        "pmc_kreplay": (
            f"--pmc SQ_WAVES {counter('TCC_HIT_sum')} {counter('TA_BUSY_avr')} --replay-mode kernel "
            "--kernel-replay-beta-enabled",
            "",
        ),
        "spm_ok": (
            "--spm-beta-enabled --spm SQ_WAVES --spm-sample-interval 8192 --spm-sample-interval-unit sclk_cycles",
            "",
        ),
        "att_semask": (f"--att --att-shader-engine-mask {se_all} --kernel-include-regex k_scratch", ""),
        "pcs_csv": (
            "--pc-sampling-beta-enabled --pc-sampling-unit time --pc-sampling-method host_trap "
            "--pc-sampling-interval 1000 -f csv",
            "",
        ),
        "pcs_stoch_csv": (
            "--pc-sampling-beta-enabled --pc-sampling-unit cycles --pc-sampling-method stochastic "
            "--pc-sampling-interval 1048576 -f csv",
            "",
        ),
        "fmt_all": ("--sys-trace -f csv json pftrace otf2 rocpd", ""),
        "c_all_trace": (
            "--sys-trace --hsa-trace --memory-allocation-trace --scratch-memory-trace --kfd-trace --stats --summary "
            "--summary-output-file SUMMARY -f csv json pftrace otf2 rocpd",
            "",
        ),
        "c_pmc_kt": ("--pmc SQ_WAVES --kernel-trace --memory-copy-trace", ""),
        "c_pmc_kt_period": (
            "--pmc SQ_WAVES --kernel-trace --collection-period 0:500:0 --collection-period-unit msec",
            "",
        ),
        "c_pcs_kt": (f"{PCS} --pc-sampling-interval 1000 --kernel-trace --memory-copy-trace", ""),
        "c_att_kt": ("--att --kernel-trace --memory-copy-trace --kernel-include-regex k_scratch", ""),
    }


def unsupported(opts, envx):
    """The first feature the options need that the GPU under test lacks, or ''."""
    p = hw()
    o = f" {opts} {envx} "
    methods = p.get("pcs_methods", ["host_trap", "stochastic"])
    if " --pc-sampling-beta-enabled " in o:
        m = "stochastic" if "--pc-sampling-method stochastic" in o else "host_trap"
        if m not in methods:
            return f"pc_sampling_{m}"
    if (" --spm " in o or " --spm-beta-enabled " in o) and not p.get("spm", True):
        return "spm"
    if " --att " in o and not p.get("att", True):
        return "thread_trace"
    if " HSA_XNACK=1 " in o and not p.get("xnack", True):
        return "xnack"
    return ""


def check(out, log):
    """feat_check: files, CSV rows, kernels per name, rocpd counts, errors, done."""
    csv.field_size_limit(1 << 30)
    parts, kern = [], collections.Counter()
    for f in sorted(out.rglob("*")) if out.exists() else []:
        if not f.is_file():
            continue
        name = re.sub(r"^.*?run_", "", f.name)
        if f.suffix == ".csv":
            with open(f, newline="") as fh:
                rows = list(csv.DictReader(fh))
            parts.append(f"{name}:{len(rows)}")
            if name.endswith("kernel_trace.csv"):
                for r in rows:
                    kern[re.sub(r"\(.*", "", r.get("Kernel_Name", "")).replace("void ", "")] += 1
            if name.endswith("counter_collection.csv"):
                parts[-1] += f"(dispatches={len({r['Dispatch_Id'] for r in rows})})"
        elif f.suffix == ".db":
            parts.append(f"{name}:" + rocpd_counts(f, kern))
        else:
            parts.append(f"{name}:{-(-f.stat().st_size // 1024)}KB")  # rounded up: a non-empty file is never 0KB
    text = log.read_text(errors="replace") if log.exists() else ""
    errs = [
        ln
        for ln in text.splitlines()
        if (re.match(r"^[EF]\d{4} ", ln) or "Traceback" in ln or ("error" in ln.lower() and "rocprof" in ln.lower()))
        and "Opened result file" not in ln
    ]
    kstr = " ".join(f"{k}={v}" for k, v in sorted(kern.items()) if k.startswith("k_") or "copyBuffer" in k)
    first = " first=" + errs[0][:160] if errs else ""
    return f"files[{' '.join(parts)}] kernels[{kstr}] errors={len(errs)}{first} done={'DONE' in text}"


def rocpd_counts(f, kern):
    try:
        db = sqlite3.connect(f)
    except sqlite3.Error:
        return "db_error"
    n = {}
    for view in ("memory_copies", "memory_allocations", "scratch_memory"):
        with contextlib.suppress(sqlite3.Error):
            n[view] = db.execute(f"select count(*) from {view}").fetchone()[0]  # nosec B608 - fixed table names
    try:
        for nm, c in db.execute("select name, count(*) from kernels group by name"):
            kern[re.sub(r"\(.*", "", nm).replace("void ", "")] += c
        cats = db.execute("select category, count(*) from regions group by category").fetchall()
        n["regions"] = "/".join(f"{c}:{k}" for c, k in cats)
    except sqlite3.Error:
        pass
    for tbl in ("rocpd_pmc_event", "rocpd_sample", "pc_samples"):
        with contextlib.suppress(sqlite3.Error):
            n[tbl] = db.execute(f"select count(*) from {tbl}").fetchone()[0]  # nosec B608 - fixed table names
    return ",".join(f"{k}={v}" for k, v in n.items())


def spm_after():
    """A KFD process left as a zombie or in D state for 15 s after an SPM run is a stuck SPM session: True (the shared
    budget is then used up for this boot), else False."""
    try:
        if os.stat("/proc/self/ns/pid").st_ino != INIT_PIDNS_INO:
            print("spm_after unverified(child_pid_namespace:states_of_KFD_processes_not_readable)", flush=True)
            return False
    except OSError:
        return False
    left = []
    for _ in range(30):
        left = []
        for p in os.listdir("/sys/class/kfd/kfd/proc") if os.path.isdir("/sys/class/kfd/kfd/proc") else []:
            try:
                st = re.search(r"^State:\s+(\S)", Path(f"/proc/{p}/status").read_text(), re.M)
            except OSError:
                continue
            if st and st.group(1) in "ZD":
                left.append(f"{p}:{st.group(1)}")
        if not left:
            return False
        time.sleep(0.5)
    print(f"spm_leftover pids=[{' '.join(left)}] (stuck SPM session: no more SPM sessions in this run)", flush=True)
    err = spm_budget.exhaust("a stuck SPM session was seen (feat_matrix)")
    if err:
        print(f"spm_budget exhaust error={err}", flush=True)
    return True


def is_spm(opts):
    return " --spm " in f" {opts} " or " --spm-beta-enabled " in f" {opts} "


def spm_session(name, stuck):
    """'' when an SPM session may start (one is taken from the shared budget), else why not."""
    if stuck:
        return "spm_budget"
    ok, n, cap, err = spm_budget.take(f"feat_matrix {name}")
    print(
        f"spm_budget {name} {'ok' if ok else 'exhausted'} {n}/{cap} container_local={int(spm_budget.container_local())}"
        + (f" error={err}" if err else ""),
        flush=True,
    )
    return "" if ok else "spm_budget"


def main():
    out, app, names = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    out.mkdir(parents=True, exist_ok=True)
    table = configs()
    stuck = False
    for name in names:
        opts, envx = table[name]
        u = unsupported(opts, envx)
        if not u and is_spm(opts):
            u = spm_session(name, stuck)
        if u:
            print(f"feat {name} skipped=unsupported({u})", flush=True)
            continue
        d = out / name
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        od, sf = d / "out", d / "summary.txt"
        argv = [RPV3, *opts.replace("SUMMARY", str(sf)).split(), "-d", str(od), "-o", "run", "--", app]
        env = dict(os.environ, HSA_DISABLE_COREDUMP_ON_EXCEPTION="1")
        env.update(dict(x.split("=", 1) for x in envx.split() if "=" in x))
        start = time.time()
        with open(d / "app.log", "w") as fh:
            p = subprocess.Popen(argv, env=env, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = p.wait(timeout=600)
                rc = 128 - rc if rc < 0 else rc  # as a shell reports a child killed by a signal
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, 9)
                p.wait()
                rc = 137
        wall = round(time.time() - start, 2)
        if is_spm(opts):
            stuck = spm_after() or stuck
        size = sf.stat().st_size if sf.exists() else "-"
        print(f"feat {name} rc={rc} wall_s={wall} {check(od, d / 'app.log')} summary_bytes={size}", flush=True)
        if not KEEP:
            for f in od.rglob("*") if od.exists() else []:
                if f.is_file() and f.stat().st_size > 2 << 20:
                    f.unlink()


if __name__ == "__main__":
    main()

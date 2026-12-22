# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""PyTorch and vLLM profiler scenarios on the node: run the workloads in this directory and print one line per run.

  python3 lab_torch.py tprof <out> <rounds>             torch.profiler configs in shuffled rounds, then a summary
  python3 lab_torch.py pt <out> <phase>...              kineto | children | firstops | graph | faults | ddp
  python3 lab_torch.py batch <out> <phase>...           carveout | libs | attach
  python3 lab_torch.py c1b <out> <runs> <mode>...       all-reduce sweep, one process per GPU, per profiler mode
  python3 lab_torch.py vllm <out>                       vLLM engine profiler, rocprofv3 on the engine, 20 windows
  python3 lab_torch.py vllm_compiler_trace <out>        vLLM under --hip-compiler-trace (CSV, rocpd, spawned workers)
  python3 lab_torch.py feat <out> <feat_app> <config>...  rocprofv3 feature configurations (feat_matrix.py)

Run with the PyTorch environment's interpreter; rocprofv3 is taken from PATH (ROCPROFV3 wins). The GPU is the one in
ROCR_VISIBLE_DEVICES (multi-GPU phases use every GPU listed there). Each run is bounded by its own time limit: a run
killed by it reports rc 124 and every process of the run is killed (also the processes a run leaves behind when it
exits; nothing outside the run); a run killed by signal N reports 128 + N, as a shell does. Every run's exit status is
printed (rc=<n>), for the oracles to judge. ROCM_TEST_PROFILER_LAB_BUDGET_S (set by the cases below their own time
limit) bounds the whole command: each run's limit is cut to the time left, and a run the budget leaves no time for is
not started and printed with rc=None (a "lab_not_started" line names it). Shuffled run orders use
ROCM_TEST_PROFILER_SEED (the cases pass the area's session seed, so the order differs per session; 0 when run by hand
without it) and are printed.
ROCM_TEST_PROFILER_KEEP_OUTPUTS=1 keeps the profiler output directories.
"""

import collections
import contextlib
import glob
import json
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import _node_helper_path  # noqa: F401 - puts the node helper on sys.path
from exit_status import crash_lines
import privileged
import procs

HERE = Path(__file__).resolve().parent
PY = sys.executable
RPV3 = os.environ.get("ROCPROFV3") or shutil.which("rocprofv3") or "rocprofv3"
KEEP = os.environ.get("ROCM_TEST_PROFILER_KEEP_OUTPUTS") == "1"
SEED = int(os.environ.get("ROCM_TEST_PROFILER_SEED") or 0)
RNG = random.Random(SEED)  # nosec B311 - the run order, not a secret
BUDGET_S = float(os.environ.get("ROCM_TEST_PROFILER_LAB_BUDGET_S") or 0)
START = time.monotonic()
MIN_RUN_S = 30.0


def out(line=""):
    print(line, flush=True)


def log(msg):
    out(f"[{time.strftime('%H:%M:%S')}] {msg}")


def left():
    """Seconds left of the command's budget (ROCM_TEST_PROFILER_LAB_BUDGET_S), None without a budget."""
    return None if not BUDGET_S else BUDGET_S - (time.monotonic() - START)


def run(cmd, *, timeout, env=None, cwd=None, log_file=None):
    """(rc, combined output) of cmd in its own session (procs.run_bounded): on timeout every process of the run is
    killed (rc 124), and processes it leaves behind are killed when it exits; a process killed by signal N is 128 + N.
    The limit is cut to the budget left; with less than MIN_RUN_S left the run is not started: (None, "").
    """
    lim = left()
    if lim is not None:
        if lim < MIN_RUN_S:
            out(f"lab_not_started {' '.join(Path(str(c)).name for c in cmd[:4])} (budget of {BUDGET_S:.0f} s used up)")
            return None, ""
        timeout = min(timeout, lim)
    e = dict(os.environ, HSA_DISABLE_COREDUMP_ON_EXCEPTION="1")
    e.update(env or {})
    if log_file:
        lf = Path(log_file)
    else:
        fd, name = tempfile.mkstemp(prefix="lab_run_", suffix=".log")
        os.close(fd)
        lf = Path(name)
    try:
        r = procs.run_bounded([str(c) for c in cmd], env=e, log_path=lf, timeout=timeout, cwd=cwd, header=False)
        txt = lf.read_text(errors="replace")
    finally:
        if not log_file:
            with contextlib.suppress(OSError):
                lf.unlink()
    return r["rc"], txt


def drop(*paths):
    if KEEP:
        return
    for p in paths:
        shutil.rmtree(p, ignore_errors=True)
        with contextlib.suppress(OSError):
            Path(p).unlink()


def grep(rx, text, flags=0):
    return [ln for ln in text.splitlines() if re.search(rx, ln, flags)]


def csv_rows(pattern, root):
    """Data rows of every file named like pattern below root (0 when none)."""
    n = 0
    for f in Path(root).rglob(pattern):
        with open(f, errors="replace") as fh:
            n += max(0, sum(1 for _ in fh) - 1)
    return n


def first_csv_rows(pattern, root):
    """Data rows of the first file named like pattern below root, or None when there is none."""
    fs = sorted(Path(root).rglob(pattern))
    if not fs:
        return None
    with open(fs[0], errors="replace") as fh:
        return max(0, sum(1 for _ in fh) - 1)


def gpus():
    return [g for g in os.environ.get("ROCR_VISIBLE_DEVICES", "0").split(",") if g != ""] or ["0"]


# ----------------------------------------------------------------------------- torch.profiler configs (tprof)
CFGS = (
    "none:train",
    "none_noreg:train",
    "cpu:train",
    "cuda:train",
    "cuda_noreg:train",
    "shapes:train",
    "stack:train",
    "memory:train",
    "flops:train",
    "schedule:train",
    "export:train",
    "none:tiny",
    "cuda:tiny",
)


def tprof(o, rounds):
    rows = []
    for r in range(1, rounds + 1):
        order = list(CFGS)
        RNG.shuffle(order)
        log(f"tprof round={r} order={','.join(order)} seed={SEED}")
        for c in order:
            name, wl = c.split(":")
            cfg = name.removesuffix("_noreg")
            env = {"ROCPROFILER_REGISTER_ENABLED": "0"} if name != cfg else {}
            rc, txt = run([PY, HERE / "torch_prof_bench.py", cfg, wl], timeout=600, env=env)
            line = "\n".join(grep(r"^TPROF", txt)) if rc == 0 else ""
            log(f"tprof round={r} name={name} wl={wl} rc={rc}")
            rows.append(f"round={r} name={name} wl={wl} {line or f'TPROF_FAILED rc={rc}'}")
    (o / "tprof_rounds.log").write_text("\n".join(rows) + "\n")
    single = []
    for c in ("memcpy", "attrib", "toggle"):
        rc, txt = run([PY, HERE / "torch_prof_bench.py", c, "train"], timeout=300)
        single += ["single " + ln for ln in grep(r"^TPROF", txt)] + [f"single_rc config={c} rc={rc}"]
    summary = tprof_summary(rows)
    (o / "tprof_summary.txt").write_text(summary)
    out(summary.rstrip("\n"))
    for ln in single:
        out(ln)


def tprof_summary(lines):  # noqa: C901 - one pass over the round lines, as printed
    d, g, extra = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    fails, runs = collections.Counter(), collections.Counter()
    for ln in lines:
        f = re.search(r"name=(\S+) wl=(\S+) (TPROF_FAILED|TPROF)", ln)
        if f:
            runs[f.group(1), f.group(2)] += 1
            fails[f.group(1), f.group(2)] += f.group(3) == "TPROF_FAILED"
        m = re.search(r"name=(\S+) (?:wl=\S+ )?TPROF (.*)", ln)
        if not m:
            continue
        j = json.loads(m.group(2))
        k = (m.group(1), j["workload"])
        if "median_ms" in j:
            d[k].append(j["median_ms"])
        if "gpu_events" in j:
            g[k].append(j["gpu_events"])
        for x in ("export_s", "trace_mb", "mb_per_step"):
            if x in j:
                extra[(k, x)].append(j[x])
        if j["config"] == "schedule":
            extra[(k, "per_step")].append(j["per_step_ms"])
    res = []
    for ln in lines:  # every run, for the oracles' paired-round intervals (``_rounds``)
        m = re.search(r"round=(\d+) name=(\S+) wl=(\S+) TPROF (.*)", ln)
        if m:
            j = json.loads(m.group(4))
            steps = ",".join(f"{v:g}" for v in j.get("steps_ms", []))
            res.append(
                f"tprof_run round={m.group(1)} name={m.group(2)} wl={m.group(3)} median_ms={j.get('median_ms')} "
                f"steps_ms={steps}"
            )
    for wl in ("train", "tiny"):
        base = statistics.median(d.get(("none", wl), [float("nan")]))
        true = statistics.median(d.get(("none_noreg", wl), [float("nan")])) if ("none_noreg", wl) in d else None
        res.append(f"== workload {wl}: baseline (plain PyTorch) median {base:.3f} ms; no-SDK baseline {true}")
        for k, v in sorted(d.items()):
            if k[1] != wl:
                continue
            m = statistics.median(v)
            sp = 100 * (max(v) / min(v) - 1) if min(v) > 0 else 0.0
            res.append(
                f"{k[0]:12s} runs={len(v)} median_ms={m:.3f} vs_plain={100 * (m / base - 1):+.2f}% "
                f"gpu_events={sorted(set(g.get(k, [])))} spread_pct={sp:.2f}"
            )
    for k, n in sorted(fails.items()):
        if n:
            res.append(f"tprof_failed name={k[0]} workload={k[1]} failed={n} of={runs[k]}")
    for (k, x), v in sorted(extra.items()):
        if x != "per_step":
            res.append(f"{k[0]} {x} {sorted(v)}")
    ps = extra.get((("schedule", "train"), "per_step"))
    if ps:
        med = [statistics.median(c) for c in zip(*ps, strict=False)]
        res.append(
            "schedule per-step median ms (wait=5 warmup=2 active=5 repeat=3): " + " ".join(f"{v:.2f}" for v in med)
        )
    return "\n".join(res) + "\n"


# ----------------------------------------------------------------------------- pt phases
def client_lines(txt):
    return [re.sub(r".*client", "client", ln) for ln in grep(r"client '.*' registered", txt)]


def ph_kineto(o, tmp):
    env = {"ROCPROFILER_LOG_LEVEL": "info"}
    rc, a = run([PY, HERE / "kineto_check.py", "profile", "20"], timeout=900, env=env, cwd=tmp)
    ev = " ".join(re.findall(r'"kineto_gpu_events": [0-9]*', a))
    out(f"kineto alone rc={rc}: {ev} | {' '.join(client_lines(a))}")
    for opts in ("--kernel-trace", "--sys-trace"):
        tag = opts.replace("-", "")
        d = tmp / f"out_{tag}"
        cmd = [RPV3, opts, "-d", d, "-o", "run", "--output-format", "csv", "--", PY, HERE / "kineto_check.py"]
        rc, u = run([*cmd, "profile", "20"], timeout=900, env=env, cwd=tmp)
        n = first_csv_rows("*kernel_trace.csv", d)
        ev = " ".join(re.findall(r'"kineto_gpu_events": [0-9]*', u))
        out(
            f"kineto under rocprofv3 {opts} rc={rc}: {ev} rocprofv3_kernel_rows={'na' if n is None else n} | "
            + ";".join(client_lines(u))
        )


# the forkserver defect's signature: each child raises this TypeError in signal.signal and exits 1 (rocprofv3's
# C-level signal handlers make signal.getsignal() return None, and the forkserver restores the handlers it saved)
SIGNAL_TYPEERROR = r"TypeError: signal handler must be signal\.SIG_IGN, signal\.SIG_DFL, or a callable object"


def ph_children(o, tmp):
    mp = HERE / "mp_torch.py"
    for meth in ("spawn", "forkserver", "fork"):
        for pinit in ("0", "1"):
            rc, t = run([PY, mp, meth, pinit, "1"], timeout=120, cwd=tmp)
            sel = "".join(ln + " " for ln in grep(r"TORCH_CHILD|exitcode|Error", t))[:400]
            out(f"child-tprof method={meth} parent_init={pinit} rc={rc}: {sel}")
    for meth in ("spawn", "forkserver"):
        rc, t = run([PY, mp, meth, "1", "1"], timeout=120, env={"ROCPROFILER_REGISTER_FORCE_LOAD": "0"}, cwd=tmp)
        sel = "".join(ln + " " for ln in grep(r"TORCH_CHILD", t))
        out(f"child-tprof+FORCE_LOAD=0 method={meth} parent_init=1 rc={rc}: {sel}")
    # the forkserver control: the same command without rocprofv3 (its children must exit 0)
    rc, t = run([PY, mp, "forkserver", "1", "0"], timeout=180, cwd=tmp)
    codes = re.findall(r"exitcode=(-?\d+)", t)
    out(
        f"child-plain method=forkserver rc={rc} exitcodes={','.join(codes) or 'none'} "
        f"errors={len(grep(r'Traceback|Segmentation|Aborted', t, re.I))}"
    )
    for meth in ("spawn", "forkserver", "fork"):
        d = tmp / f"rp_{meth}"
        rc, t = run(
            [RPV3, "--kernel-trace", "--output-format", "csv", "-d", f"{d}/%pid%", "--", PY, mp, meth, "1", "0"],
            timeout=180,
            cwd=tmp,
        )
        (tmp / f"rp_{meth}.log").write_text(t)
        sel = "".join(ln + " " for ln in grep(r"TORCH_CHILD|exitcode", t))
        errors = len(grep(r"Traceback|Segmentation|Aborted", t, re.I))
        sig = len(grep(SIGNAL_TYPEERROR, t))
        out(f"child-rocprofv3 method={meth} rc={rc} {sel} errors={errors} signal_typeerror={sig}")
        for ln in grep(SIGNAL_TYPEERROR, t)[:1]:
            out(ln[:200])
        _, c = run([PY, HERE / "count_by_pid.py", d, "sleep", "spin"], timeout=300, cwd=tmp)
        for ln in c.splitlines()[:6]:
            out(ln)
        for ln in grep(r"Traceback|Error|signal", t, re.I)[:3]:
            out(ln[:200])


def ph_firstops(o, tmp):
    for v in ("default", "off"):
        for r in (1, 2):
            env = {"ROCPROFILER_REGISTER_ENABLED": "0"} if v == "off" else {}
            rc, t = run([PY, HERE / "torch_first_ops.py"], timeout=600, env=env, cwd=tmp)
            vals = ""
            for ln in grep(r"^FIRST", t):
                f = ln.split()
                vals += f"{f[1] if len(f) > 1 else ''}={f[2] if len(f) > 2 else ''} "
            out(f"firstops register={v} run{r} rc={rc} {vals}")


def graph_sessions_script():
    """The graph sessions runner shared with the fidelity sub-area's known-bad control (PROFILER_TEST_GRAPH_SESSIONS,
    set by the case; by hand: the fidelity sub-area's drivers directory of this tree)."""
    p = os.environ.get("PROFILER_TEST_GRAPH_SESSIONS")
    return Path(p) if p else HERE.parents[1] / "fidelity" / "drivers" / "graph_profile_sessions.py"


def ph_graph(o, tmp, repeats):
    """torch.profiler on HIP-graph replay: the shared sessions runner (TORCH_GRAPH and GRAPH_RUN lines), bounded by
    the budget left."""
    lim = left()
    budget = [] if lim is None else [str(int(max(lim - 60, 0)))]
    rc, t = run([PY, graph_sessions_script(), str(repeats), *budget], timeout=7200, cwd=tmp)
    for ln in grep(r"^(TORCH_GRAPH|GRAPH_RUN) ", t):
        out(ln)
    out(f"graph sessions rc={rc}")


def ph_faults(o, tmp):
    w = [PY, HERE / "transformer_train.py", "--warmup", "5", "--iters", "30"]
    for tag, flags, runs in (
        ("sys", "--sys-trace", 8),
        ("hip_runtime", "--hip-runtime-trace", 4),
        ("kernel", "--kernel-trace", 3),
        ("none", None, 2),
    ):
        faults = 0
        for r in range(1, runs + 1):
            d = tmp / f"faults_{tag}_{r}"
            d.mkdir(parents=True, exist_ok=True)
            res = [*w, "--json-out", d / "res.json"]
            if flags:
                res = [RPV3, flags, "-d", d / "trace", "-o", "run", "--output-format", "rocpd", "--", *res]
            rc, t = run(res, timeout=600, cwd=d)
            # a run fails on a memory-fault message, a non-zero exit or a wrong result (non-finite loss)
            f = len(grep(r"MEMORY_FAULT|Memory access fault", t))
            m = re.search(r"RESULT: .* correct=([A-Za-z]*)", t)
            ok = m.group(1) if m else ""
            why = [x for x in ("memory_fault" if f else "", f"rc={rc}" if rc != 0 else "") if x]
            if ok != "True":
                why.append(f"correct={ok or 'missing'}")
            if why:
                faults += 1
                (o / f"fault_{tag}_run{r}.log").write_text(t)
            mf = re.search(r"Memory access fault.*", t)
            out(
                f"faults {tag} run{r} rc={rc} fault={f} correct={ok or 'missing'} "
                + (f"failed={','.join(why)} " if why else "")
                + (mf.group(0)[:120] if mf else "")
            )
            drop(d)
        out(f"faults {tag} SUMMARY: faults={faults} runs={runs}")


DDP_CASES = (
    ("baseline", "none", "", 120),
    ("rank0_3groups", "0", "--pmc SQ_WAVES --pmc GRBM_COUNT --pmc SQ_INSTS_VALU", 200),
    ("all_3groups", "all", "--pmc SQ_WAVES --pmc GRBM_COUNT --pmc SQ_INSTS_VALU", 240),
    (
        "mpiranks0_3groups",
        "all",
        "--mpi-world-rank-variable RANK --mpi-world-size-variable WORLD_SIZE --pmc SQ_WAVES --pmc GRBM_COUNT "
        "--pmc SQ_INSTS_VALU --profile-mpi-ranks 0",
        240,
    ),
    (
        "all_kreplay",
        "all",
        "--pmc SQ_WAVES --pmc GRBM_COUNT --pmc SQ_INSTS_VALU --replay-mode kernel --kernel-replay-beta-enabled",
        420,
    ),
    ("all_1group", "all", "--pmc SQ_WAVES", 180),
)


def ph_ddp(o, tmp):
    """--pmc in a 2-rank DDP job. all_1group is the supported set-up; the several-group cases are a documented
    limitation (application replay re-runs each rank per group; kernel replay is single-process) and only recorded."""
    d = o / "ddp"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(HERE / "ddp.py", d / "ddp.py")
    shutil.copy(HERE / "ddp_wrap.py", d / "ddp_wrap.py")
    g = gpus()
    if len(g) < 2:
        out("LAB_INFRA_ERROR ddp_needs_two_GPUs_in_ROCR_VISIBLE_DEVICES")
        return
    for name, ranks, args, cap in DDP_CASES:
        case_out = d / f"out_{name}"
        shutil.rmtree(case_out, ignore_errors=True)
        case_out.mkdir(parents=True)
        env = {
            "PROF_RANKS": ranks,
            "PROF_ARGS": "" if ranks == "none" else args,
            "CASE_OUT": str(case_out),
            "DDP_DIR": str(d),
            "ROCPROFV3": RPV3,
            "ROCR_VISIBLE_DEVICES": ",".join(g[:2]),
        }
        port = str(29500 + random.randrange(1000))  # nosec B311 - a free port, not a secret
        start = time.time()
        rc, t = run(
            [
                PY,
                "-m",
                "torch.distributed.run",
                "--nproc_per_node",
                "2",
                "--master_port",
                port,
                "--no-python",
                PY,
                d / "ddp_wrap.py",
            ],
            timeout=cap,
            env=env,
            log_file=d / f"{name}.log",
        )
        sel = ""
        for ln in grep(r"step 0 loss|done in", t):
            sel += re.sub(r".*(rank[0-9]).* (step 0 loss [0-9.]+|done in [0-9.]+s)", r"\1 \2", ln) + ";"
        out(f"ddp {name} rc={rc} elapsed={int(time.time() - start)}s {sel}")
        for ln in [x for x in grep(r"rror|imeout|FAILED", t) if "warn" not in x.lower()][:3]:
            out(ln[:200])
        passes = sorted(
            str(p.relative_to(case_out))
            for p in case_out.rglob("pass_*")
            if p.is_dir() and len(p.relative_to(case_out).parts) <= 3
        )
        out(" ".join(passes))
        if not KEEP:
            for f in case_out.rglob("*.db"):
                if f.stat().st_size > 1 << 20:
                    f.unlink()


# ----------------------------------------------------------------------------- batch phases
def ph_carveout(o, tmp):
    for m in ("none", "--kernel-trace", "--sys-trace", "--hip-runtime-trace"):
        d = tmp / "cv"
        shutil.rmtree(d, ignore_errors=True)
        cmd = [PY, HERE / "torch_carveout.py"]
        if m != "none":
            cmd = [RPV3, m, "--output-format", "csv", "-d", d, "-o", "run", "--", *cmd]
        rc, t = run(cmd, timeout=900, cwd=tmp)
        r = "".join(ln + " " for ln in grep(r"CARVE", t))
        out(f"carveout mode={m} rc={rc} | {r}")
        if rc:  # where the run died: its signature can be matched
            for x in crash_lines(t):
                out(f"  crash: {x}")
        drop(d)


LIBS_CODE = """
import re, torch
torch.ones(1, device="cuda")
pat = r"amdhip64|hsa-runtime64|rocprofiler-sdk|roctracer|roctx|rocprofiler-register"
with open("/proc/self/maps") as fh:
    libs = sorted({ln.split()[-1] for ln in fh if re.search(pat, ln)})
print("i11 torch", torch.__version__, "loaded:")
for x in libs:
    print("   ", x)
"""


def ph_libs(o, tmp):
    rc, t = run([PY, "-c", LIBS_CODE], timeout=600, cwd=tmp)
    out(t.rstrip("\n"))
    out(f"i11 probe rc={rc}")


def as_root(cmd, env):
    """(argv, env) of cmd as root (directly as root, else through sudo -n) with PATH, the library path, ROCM_PATH,
    ROCR_VISIBLE_DEVICES, PYTHONPATH and env passed by name (privileged.as_root)."""
    keep = {
        k: os.environ[k]
        for k in ("PATH", "LD_LIBRARY_PATH", "ROCM_PATH", "ROCR_VISIBLE_DEVICES", "PYTHONPATH")
        if k in os.environ
    }
    return privileged.as_root([str(c) for c in cmd], {**keep, **env}), {}


def ph_attach(o, tmp):
    """Attach to a PyTorch process started with ROCP_TOOL_ATTACH=1; then torch.profiler in the same process."""
    for case in ("noattach", "attach"):
        lg = o / f"at06_{case}.log"
        d = tmp / f"at06_{case}"
        cmd, env = as_root([PY, HERE / "torch_attach_target.py", "60", "45"], {"ROCP_TOOL_ATTACH": "1"})
        fh = open(lg, "w")  # noqa: SIM115 - the target writes into it until it is waited for below
        tgt = procs.spawn_group(
            cmd,
            env=dict(os.environ, HSA_DISABLE_COREDUMP_ON_EXCEPTION="1", **env),
            stdout=fh,
            stderr=subprocess.STDOUT,
            cwd=tmp,
        )
        time.sleep(15)
        pid = target_pid(tgt.pid)
        if case == "attach":
            n = 0
            for c in glob.glob(f"/proc/{pid}/task/*/comm"):
                with contextlib.suppress(OSError), open(c) as cf:
                    n += "rocp-bg-attach" in cf.read()
            out(f"at06 attach_thread={n}")
            acmd, aenv = as_root(
                [
                    RPV3,
                    "--attach",
                    str(pid),
                    "--attach-duration-msec",
                    "10000",
                    "--kernel-trace",
                    "--marker-trace",
                    "--output-format",
                    "csv",
                    "-d",
                    d,
                    "-o",
                    "run",
                ],
                {},
            )
            rc, at = run(acmd, timeout=120, env=aenv, cwd=tmp, log_file=o / "at06_rocprofv3.log")
            k, mk = csv_rows("*kernel_trace.csv", d), csv_rows("*marker_api_trace.csv", d)
            out(f"at06 attach rc={rc} kernels={k} marker_records={mk}")
            for ln in grep(r"error|fail", at, re.I)[:3]:
                out(ln[:200])
            for ln in grep(r"rocp-bg-attach|rocattach.cpp:(255|385)", at)[:2]:
                out(ln[:240])
        try:
            trc = procs.shell_rc(tgt.wait(timeout=180))
        except subprocess.TimeoutExpired:
            procs.kill_group(tgt.pid)
            trc = procs.shell_rc(tgt.wait())
        fh.close()
        t = lg.read_text(errors="replace")
        win = " ".join(grep(r"TPROF_WINDOW", t))
        out(f"at06 {case} target_rc={trc} {win} steps={len(grep(r'STEP', t))}")
        if os.geteuid() != 0:
            privileged.run_as_root(["rm", "-rf", str(d)])
        drop(d)


def target_pid(pid):
    """The Python process of the target: pid itself, or its child when it was started through sudo."""
    if os.geteuid() == 0:
        return pid
    for _ in range(50):
        for p in Path("/proc").iterdir():
            if p.name.isdigit():
                with contextlib.suppress(OSError):
                    st = (p / "stat").read_text().rsplit(")", 1)[1].split()
                    if int(st[1]) == pid and "torch_attach_target" in (p / "cmdline").read_text(errors="replace"):
                        return int(p.name)
        time.sleep(0.1)
    return pid


# ----------------------------------------------------------------------------- collectives, one process per GPU
ALLREDUCE_MODES = {
    "none": [],
    "kernel": ["--kernel-trace"],
    "rccl": ["--rccl-trace"],
    "sys": ["--sys-trace"],
    "kt_cp": ["--kernel-trace", "--collection-period", "1:1:0", "2:1:40"],
    "kt_sel": ["--kernel-trace", "--selected-regions"],
}


def c1b(o, n, modes):
    """One process per GPU (every GPU in ROCR_VISIBLE_DEVICES); a run killed by the 300 s limit counts as hung. One
    discarded warm-up run of the first mode (run0), then n rounds of every mode in a seeded random order per round."""
    ngpu = len(gpus())
    items = [(modes[0], 0)]  # one discarded warm-up run of the first mode (the unprofiled one)
    for r in range(1, n + 1):
        order = list(modes)
        RNG.shuffle(order)
        items += [(m, r) for m in order]
    log(f"c1b order={','.join(f'{m}:{r}' for m, r in items)} seed={SEED} (run0: warm-up, discarded)")
    for m, r in items:
        d = o / f"c1b_{m}_{r}"
        shutil.rmtree(d, ignore_errors=True)
        prefix = (
            [RPV3, *ALLREDUCE_MODES[m], "--output-format", "csv", "-d", f"{d}/%pid%", "-o", "run", "--"]
            if ALLREDUCE_MODES[m]
            else []
        )
        env = {"TOGGLE": "1" if m == "kt_sel" else "0", "NCCL_DEBUG": "WARN", "OMP_NUM_THREADS": "4"}
        start = time.time()
        rc, t = run(
            [
                *prefix,
                PY,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node",
                str(ngpu),
                HERE / "c1b_allreduce.py",
            ],
            timeout=300,
            env=env,
            log_file=o / f"{m}_r{r}.log",
        )
        ntr = len(list(d.rglob("*kernel_trace.csv"))) if d.exists() else 0
        rows = csv_rows("*rccl_api_trace.csv" if m == "rccl" else "*kernel_trace.csv", d) if d.exists() else 0
        sizes = grep(r"^C1B size", t)
        bw = ""
        for ln in sizes:
            f = ln.split()
            a = f[1].split("=")[1] if len(f) > 1 and "=" in f[1] else ""
            b = f[3].split("=")[1] if len(f) > 3 and "=" in f[3] else ""
            bw += f"{a}:{b} "
        out(
            f"c1b mode={m} run{r} rc={rc} elapsed={int(time.time() - start)}s sizes={len(sizes)} "
            f"kernel_trace_files={ntr} trace_rows={rows} {bw}"
        )
        if "C1B toggle library_missing=" in t:
            out("c1b roctx_library_missing=1")
        time.sleep(2)
        drop(d)


# ----------------------------------------------------------------------------- vLLM
def vllm(o):
    tmp = o / "vtmp"
    env = {"HF_HUB_OFFLINE": "1"}
    _, t = run(
        [
            PY,
            "-c",
            "import sys,torch,vllm,multiprocessing as mp; print('python', sys.version.split()[0], 'torch', "
            "torch.__version__, 'vllm', vllm.__version__, 'start', mp.get_start_method())",
        ],
        timeout=600,
        env=env,
    )
    out(t.strip())
    vc = HERE / "vllm_check.py"

    def one(tag, cap, cmd):
        drop(tmp)
        tmp.mkdir(parents=True, exist_ok=True)
        start = time.time()
        rc, txt = run(cmd, timeout=cap, env=env, log_file=o / f"{tag}.log")
        marks = "".join(ln + " " for ln in grep(r"^VLLM_(READY|GEN|DONE)", txt))
        out(f"vllm {tag} rc={rc} elapsed={int(time.time() - start)}s {marks}")
        for ln in grep(r"^VLLM_(TRACE|CYCLE_TRACES) ", txt)[:8]:
            out(ln)
        for ln in grep(r"Traceback|Error:|Segmentation|Aborted|memory access fault|hang", txt, re.I)[:4]:
            out(ln[:220])
        return txt

    def counts(d):
        _, c = run([PY, HERE / "count_by_pid.py", d], timeout=300)
        for ln in c.splitlines()[:8]:
            out(ln)

    one("plain", 600, [PY, vc, "plain", tmp / "p"])
    one("tprof", 600, [PY, vc, "tprof", tmp / "tp"])
    cy = one("cycles20", 900, [PY, vc, "cycles", tmp / "cy", "20"])
    out(" ".join(ln.split()[2] for ln in grep(r"^VLLM_CYCLE \d", cy) if len(ln.split()) > 2))
    for tag, opts, mode in (
        ("rpv3_kernel", "--kernel-trace", "plain"),
        ("rpv3_sys", "--sys-trace", "plain"),
        ("rpv3_kernel_tprof", "--kernel-trace", "tprof"),
    ):
        sub = {"rpv3_kernel": "rk", "rpv3_sys": "rs", "rpv3_kernel_tprof": "rkt"}[tag]
        target = tmp / ("tp2" if mode == "tprof" else "p")
        one(tag, 900, [RPV3, opts, "--output-format", "csv", "-d", f"{tmp}/{sub}/%pid%", "--", PY, vc, mode, target])
        counts(tmp / sub)
    drop(tmp)
    log("vllm done")


def vllm_compiler_trace(o):
    for r, fmt, extra in (
        ("csv", "csv", {}),
        ("rocpd", "rocpd", {}),
        ("spawn", "csv", {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"}),
    ):
        lg = o / f"s10_{r}.log"
        rc, t = run(
            [
                RPV3,
                "--hip-compiler-trace",
                "-f",
                fmt,
                "-d",
                f"{o}/{r}/%pid%",
                "--",
                PY,
                HERE / "vllm_check.py",
                "plain",
                o / f"p_{r}",
            ],
            timeout=1200,
            env={"HF_HUB_OFFLINE": "1", **extra},
            log_file=lg,
        )
        out(f"S10 run={r} rc={rc} generated={len(grep(r'^VLLM_GEN', t))} mmap_error={len(grep(r'mmap failed', t))}")
        for ln in grep(r"ring_buffer|mmap failed|Aborted", t)[:2]:
            out(ln)
        drop(o / r, o / f"p_{r}")


def main(argv):
    what, o = argv[0], Path(argv[1]).resolve()
    o.mkdir(parents=True, exist_ok=True)
    tmp = o / "tmp"
    if what == "tprof":
        tprof(o, int(argv[2]))
        return
    if what == "c1b":
        c1b(o, int(argv[2]), argv[3:])
        return
    if what == "vllm":
        vllm(o)
        return
    if what == "vllm_compiler_trace":
        vllm_compiler_trace(o)
        return
    if what == "feat":
        rc, t = run([sys.executable, HERE / "feat_matrix.py", o / "feat", *argv[2:]], timeout=7200)
        for ln in grep(r"^(feat |spm_)", t):
            out(ln[:400])
        out(f"feat_matrix rc={rc}")
        return
    phases = {
        "kineto": ph_kineto,
        "children": ph_children,
        "firstops": ph_firstops,
        "faults": ph_faults,
        "ddp": ph_ddp,
        "carveout": ph_carveout,
        "libs": ph_libs,
        "attach": ph_attach,
    }
    for ph in argv[2:]:
        name, _, arg = ph.partition("=")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        if name == "graph":
            ph_graph(o, tmp, int(arg or 5))
        else:
            phases[name](o, tmp)
        drop(tmp)
        log(f"phase {name} done")


if __name__ == "__main__":
    main(sys.argv[1:])

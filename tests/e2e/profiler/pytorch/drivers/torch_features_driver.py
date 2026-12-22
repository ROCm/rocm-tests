# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# ruff: noqa: C901 - the checks of each configuration stay in one function, in the order the scenario defines

"""PyTorch profiling features: do torch.profiler (Kineto), Triton's Proton and rocprofv3 report the same work?

torch_features.py runs one case per process with known iteration counts inside the NVTX range "rpo:window": eager
GEMM + copies, record_function and NVTX markers, torch.compile in the default, max-autotune and reduce-overhead (HIP
graph) modes, a hand-written @triton.jit kernel (launches counted by Triton's launch hook), memory snapshots (also with
the hipMallocAsync allocator), the execution-trace observer (also with max-autotune forced onto Inductor's Triton GEMM
template), 5,000 launches against Kineto's event limit, a 2-rank all_reduce under torchrun, and work on a known torch
device with memory profiling (under the GPU-under-test mask, and under a renumbering mask: the second GPU first, the GPU
under test second, so torch device cuda:1 is node GPU N). Each case runs without a tool (the reference), then under
the tools that apply to it:
torch.profiler, rocprofv3 (kernel, copy and marker trace, cut to the window), both together, Proton (default backend,
imported after or before torch), Proton with torch.profiler, Proton under rocprofv3, a late `import triton.profiler`
without a Proton session under rocprofv3, and PC sampling on the Triton kernel.

Checks: every kernel name occurs a multiple of the iteration count in the window and the tools agree name by name (a
`.kd` suffix is ignored for the comparison and reported); copies, markers, graph launches and Triton launches match the
known counts; Inductor's CPU-side launch ranges match its GPU kernels, carry kernel_file and kernel_hash and
correlate to hipModuleLaunchKernel; kernels carry the torch device index, the same number as the memory events and
deviceProperties of the same trace (known defect: with any visible-devices mask, ROCR_ or HIP_/CUDA_VISIBLE_DEVICES,
torch.profiler
labels them with the node index; without the renumbering mask the check cannot tell on node GPU 0); PC samples on the
Triton kernel are decoded; a full Kineto buffer is reported, not silent (the kernel and launch-call records kept at the
limit are reported: one counter covers both);
collective kernels carry the collective's metadata; snapshots and execution traces are complete. Failures that match a
known finding are tagged with it.

  python3 torch_features_driver.py <out_dir> <python>
Environment: ROCR_VISIBLE_DEVICES, PROFILER_TEST_GPU2 (second GPU), ROCPROFV3, ROCM_TEST_PROFILER_FEATURES_CASES /
ROCM_TEST_PROFILER_FEATURES_MODES (comma lists).
"""

import collections
import contextlib
import csv
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

from _driver_common import checked_keys, clock_gap_tag, hw_supports, log, no_core, setup, verdict

OUT = Path(sys.argv[1])
HERE = Path(__file__).resolve().parent
WORKLOAD = HERE / "torch_features.py"
PY = sys.argv[2] if len(sys.argv) > 2 else sys.executable
RPV3 = os.environ.get("ROCPROFV3") or shutil.which("rocprofv3") or "rocprofv3"
TEST = setup("rpo_360_pytorch_profiling_features")
N = int(os.environ.get("TORCH_FEATURES_N", "20"))

RP = ["--kernel-trace", "--memory-copy-trace", "--marker-trace", "-f", "csv"]
RP_PCS = [
    "--kernel-trace",
    "--marker-trace",
    "--pc-sampling-beta-enabled",
    "--pc-sampling-unit",
    "time",
    "--pc-sampling-method",
    "host_trap",
    "--pc-sampling-interval",
    "100",
    "-f",
    "csv",
]
MODES = {  # mode: (rocprofv3 options or None, environment for the workload)
    "none": (None, {}),
    "tprof": (None, {"TORCH_FEATURES_TPROF": "1"}),
    "rocprofv3": (RP, {}),
    "rocprofv3_tprof": (RP, {"TORCH_FEATURES_TPROF": "1"}),
    "proton": (None, {"TORCH_FEATURES_PROTON": "late"}),
    "proton_early": (None, {"TORCH_FEATURES_PROTON": "early"}),
    "proton_tprof": (None, {"TORCH_FEATURES_PROTON": "late", "TORCH_FEATURES_TPROF": "1"}),
    "rocprofv3_proton": (RP, {"TORCH_FEATURES_PROTON": "late"}),
    "rocprofv3_proton_import": (RP, {"TORCH_FEATURES_PROTON": "import"}),  # late import only, no Proton session
    "rocprofv3_pcs": (
        RP_PCS,
        {"TORCH_FEATURES_TRITON_ITERS": "400", "TORCH_FEATURES_TRITON_ELEMS": str(1 << 24)},
    ),  # ~1 ms per launch
    "tprof_limit": (None, {"TORCH_FEATURES_TPROF": "1"}),  # plus a KINETO_CONFIG file with ROCTRACER_MAX_EVENTS=2000
}
BASIC = ["none", "tprof", "rocprofv3"]
PROTON_MODES = ["proton", "proton_early", "proton_tprof", "rocprofv3_proton", "rocprofv3_proton_import"]
CASES = {  # test case: (workload case, extra environment, modes)
    "eager": ("eager", {}, [*BASIC, "rocprofv3_tprof"]),
    "markers": ("markers", {}, BASIC),
    "compile_default": ("compile_default", {}, [*BASIC, "rocprofv3_tprof", *PROTON_MODES]),
    "compile_autotune": ("compile_autotune", {"TORCH_FEATURES_GEMM_BACKENDS": "TRITON"}, BASIC),
    "compile_graphs": ("compile_graphs", {}, BASIC),
    "triton_jit": ("triton_jit", {}, BASIC + PROTON_MODES + ["rocprofv3_pcs"]),
    "memsnap": ("memsnap", {}, BASIC),
    "memsnap_async": ("memsnap", {"PYTORCH_HIP_ALLOC_CONF": "backend:hipMallocAsync"}, ["none"]),
    "exec_trace": ("exec_trace", {}, ["none", "rocprofv3"]),
    # GEMM backend TRITON only: Inductor's Triton GEMM template (triton_tem_*), the kernel the known defect is about
    "exec_trace_autotune": (
        "exec_trace",
        {"TORCH_FEATURES_COMPILE_MODE": "max-autotune-no-cudagraphs", "TORCH_FEATURES_GEMM_BACKENDS": "TRITON"},
        ["none"],
    ),
    "limit": ("limit", {}, ["none", "tprof", "tprof_limit"]),
    "collective": ("collective", {}, BASIC),
    "device_label": ("device", {"TORCH_FEATURES_PROFILE_MEMORY": "1"}, ["none", "tprof"]),
    "device_label_renumbered": (
        "device",
        {"TORCH_FEATURES_PROFILE_MEMORY": "1"},
        ["none", "tprof"],
    ),  # mask set in run()
}
KNOWN = {  # check: (modes, finding)
    "tprof_gpu_empty": ({"rocprofv3_tprof"}, "kineto_under_rocprofv3"),
    "kernel_name_kd_suffix": (
        {"tprof", "rocprofv3_tprof", "proton_tprof", "tprof_limit"},
        "tprof_kernel_name_kd_suffix",
    ),
    "device_index_not_torch_index": ({"tprof", "proton_tprof", "tprof_limit"}, "tprof_device_index"),
    "kernel_device_not_memory_device": ({"tprof"}, "tprof_device_index"),
    "proton_no_data": ({"proton", "proton_tprof", "rocprofv3_proton"}, "proton_late_no_data"),
    "tprof_gpu_empty_with_proton": ({"proton_tprof"}, "proton_late_no_data"),
    # the late triton.profiler import ends rocprofv3's kernel trace, not proton.start()
    "rocprofv3_lost_kernels_after_proton": ({"rocprofv3_proton", "rocprofv3_proton_import"}, "proton_late_rocprofv3"),
    "kineto_limit_silent": ({"tprof_limit"}, "kineto_buffer_full_silent"),
    # a late import plus any code object loaded after it aborts at exit (rocprofiler-sdk code-object teardown)
    "crash_at_exit": (
        {"proton", "proton_tprof", "rocprofv3_proton", "rocprofv3_proton_import"},
        "proton_late_exit_abort",
    ),
    # template kernels (triton_tem_*) have neither kernel_file nor kernel_hash in their launch ranges
    "inductor_range_args_missing": ({"tprof", "none", "rocprofv3"}, "inductor_kernel_file_missing"),
    "et_kernel_file_missing": ({"none"}, "inductor_kernel_file_missing"),
}


# the late-import exit abort's signature: SIGABRT (Python's -6 or a shell's 134) with std::out_of_range in the output
ABORT_RCS = (-6, 134)
OUT_OF_RANGE = re.compile(r"std::out_of_range|unordered_map::at")

# KFD offers only the PC-sampling configuration of a session another process on the node holds: refused up front
PCS_REFUSED = "PC sampling configuration is not supported on any of the agents"


def has_kd(name):
    return name.endswith(".kd") or name.endswith(" [clone .kd]")


def strip_kd(name):
    """Kernel name without the descriptor suffix: `.kd`, or ` [clone .kd]` once a C++ name is demangled with it."""
    for s in (" [clone .kd]", ".kd"):
        if name.endswith(s):
            return name[: -len(s)]
    return name


MASK_VARS = ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")


def mask_env():
    return " ".join(f"{k}={os.environ[k]}" for k in MASK_VARS if os.environ.get(k)) or "no visible-devices mask"


def device_check_discriminates():
    """Known defect: torch.profiler labels kernels with the node GPU index (ROCR_ or HIP_/CUDA_VISIBLE_DEVICES masking
    alike;
    plain torchrun without masking labels correctly). cuda:0 on node GPU 0 gives the same label either way."""
    firsts = [os.environ[k].split(",")[0].strip() for k in MASK_VARS if os.environ.get(k)]
    return any(f not in ("", "0") for f in firsts)


def gpus():
    g1 = (os.environ.get("ROCR_VISIBLE_DEVICES") or "0").split(",")[0]
    g2 = os.environ.get("PROFILER_TEST_GPU2", "")
    return g1, (g2 if g2 and g2 != g1 else "")


def renumber_mask():
    """(ROCR_VISIBLE_DEVICES, torch index of the GPU under test) for which the torch index differs from the node index,
    or None without a second GPU. The GPU under test is the only one used; the other is only visible."""
    g1, g2 = gpus()
    if not g2:
        return None
    return (f"{g1},{g2}", 0) if g1 == "1" else (f"{g2},{g1}", 1)


def run(case, mode):
    wcase, cenv, _ = CASES[case]
    prefix, menv = MODES[mode]
    d = OUT / case / mode
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    g1, g2 = gpus()
    env = dict(
        os.environ,
        HSA_DISABLE_COREDUMP_ON_EXCEPTION="1",
        PYTHONDONTWRITEBYTECODE="1",
        TORCH_FEATURES_N=str(N),
        TORCHINDUCTOR_CACHE_DIR=str(d / "inductor" if case == "compile_autotune" else OUT / "inductor"),
        TRITON_CACHE_DIR=str(OUT / "triton"),
        **cenv,
        **menv,
    )
    if mode == "tprof_limit":
        (d / "kineto.conf").write_text("ROCTRACER_MAX_EVENTS=2000\n")
        env["KINETO_CONFIG"] = str(d / "kineto.conf")
        # judged at Kineto's default log level (a warning only with KINETO_LOG_LEVEL=1)
        env.pop("KINETO_LOG_LEVEL", None)
    if case == "device_label_renumbered":
        mask, idx = renumber_mask()
        for k in MASK_VARS:
            env.pop(k, None)
        env.update(ROCR_VISIBLE_DEVICES=mask, TORCH_FEATURES_DEVICE=str(idx))
    app = [PY, str(WORKLOAD), wcase, str(d / "app")]
    if case == "collective":
        env["ROCR_VISIBLE_DEVICES"] = f"{g1},{g2}"
        pre = (
            [RPV3, *prefix, "-d", str(d / "rp" / "%pid%"), "-o", "run", "--log-level", "warning", "--"]
            if prefix
            else []
        )
        port = str(29500 + os.getpid() % 2000)
        cmd = [PY, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port", port, "--no-python"]
        cmd += pre + app
    elif prefix:
        cmd = [RPV3, *prefix, "-d", str(d / "rp"), "-o", "run", "--log-level", "warning", "--", *app]
    else:
        cmd = app
    mask = " ".join(f"{k}={env[k]}" for k in MASK_VARS if env.get(k)) or "no visible-devices mask"
    t0 = time.time()
    p = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
        preexec_fn=no_core,
    )
    try:
        txt, _ = p.communicate(timeout=1200)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        txt, _ = p.communicate()
        rc = 124
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(p.pid, signal.SIGKILL)
    (OUT / case / f"{mode}.log").write_text(txt)
    m = re.findall(r"^CASE \S+ (.*)$", txt, re.M)
    kv = dict(re.findall(r"(\w+)=(\S+)", m[-1])) if m else {}
    return dict(rc=rc, wall=time.time() - t0, kv=kv, dir=d, log=txt, mask=mask)


# --- readers -------------------------------------------------------------------------------------------------------


def read_tprof(d):
    """None without a trace, {"unreadable": error} when the file is not valid JSON (e.g. cut by a crash)."""
    f = d / "app" / "tprof.json"
    if not f.exists():
        return None
    try:
        with open(f) as fh:
            data = json.load(fh)
    except ValueError as e:
        return {"unreadable": f"{type(e).__name__}: {str(e)[:80]}"}
    ev = data.get("traceEvents", [])
    t = dict(
        kernels=[e for e in ev if e.get("cat") == "kernel"],
        copies=[e for e in ev if e.get("cat") == "gpu_memcpy"],
        runtime=[e for e in ev if e.get("cat") == "cuda_runtime"],
        cpu=[e for e in ev if e.get("cat") in ("cpu_op", "user_annotation")],
        gpu_ann=[e for e in ev if e.get("cat") == "gpu_user_annotation"],
        # profile_memory=True: allocator events of GPU memory (Device Type 1) carry the torch device index
        mem=[
            e
            for e in ev
            if e.get("cat") == "cpu_instant_event"
            and e.get("name") == "[memory]"
            and e.get("args", {}).get("Device Type") == 1
        ],
        props=[p for p in data.get("deviceProperties", []) if isinstance(p, dict)],
    )
    t["per_name"] = collections.Counter(strip_kd(e["name"]) for e in t["kernels"])
    return t


def _csvs(d, suffix):
    rows = []
    for f in sorted(d.rglob(f"*{suffix}")):
        with open(f, errors="replace") as fh:  # a row cut by a crash has missing fields (None): dropped
            rows.append((f.parent, [r for r in csv.DictReader(fh) if None not in r.values() and None not in r]))
    return rows


def read_rp(d):
    """Per process directory: kernels, copies, markers in the rpo:window range (None if no window)."""
    out = []
    marks = dict(_csvs(d / "rp", "marker_api_trace.csv"))
    kern = dict(_csvs(d / "rp", "kernel_trace.csv"))
    cop = dict(_csvs(d / "rp", "memory_copy_trace.csv"))
    pcs = dict(_csvs(d / "rp", "pc_sampling_host_trap.csv"))
    for pdir in sorted(set(kern) | set(marks)):
        w = [r for r in marks.get(pdir, []) if r["Function"] == "rpo:window"]
        if w:
            s, e = int(w[0]["Start_Timestamp"]), int(w[0]["End_Timestamp"])
            inside = lambda r, s=s, e=e: int(r["Start_Timestamp"]) >= s and int(r["End_Timestamp"]) <= e  # noqa: E731
        else:
            inside = None
        ks = kern.get(pdir, [])
        out.append(
            dict(
                window=bool(w),
                all_kernels=ks,
                kernels=[r for r in ks if inside and inside(r)],
                copies=[r for r in cop.get(pdir, []) if inside and inside(r)],
                markers=[r for r in marks.get(pdir, []) if inside and inside(r)],
                pcs=pcs.get(pdir, []),
            )
        )
    for o in out:
        o["per_name"] = collections.Counter(strip_kd(r["Kernel_Name"]) for r in o["kernels"])
    return out


def read_proton(d):
    f = d / "app" / "proton.hatchet"
    if not f.exists():
        return None
    try:
        with open(f) as fh:
            data = json.load(fh)
    except ValueError as e:
        return {"unreadable": f"{type(e).__name__}: {str(e)[:80]}"}
    names = collections.Counter()
    nodes = 0

    def walk(n):
        nonlocal nodes
        nm = n.get("frame", {}).get("name")
        if nm and nm != "ROOT":
            nodes += 1
            names[strip_kd(nm)] += int(n.get("metrics", {}).get("count", 0) or 0)
        for c in n.get("children", []):
            walk(c)

    if data:
        walk(data[0])
    return dict(nodes=nodes, per_name=names)


# --- checks --------------------------------------------------------------------------------------------------------


def multiples(per_name, n):
    return {k: v for k, v in per_name.items() if v % n}


LAUNCH_CALLS = ("hipLaunchKernel", "hipExtLaunchKernel", "hipModuleLaunchKernel", "hipExtModuleLaunchKernel")


def launch_calls(t):
    """HIP kernel-launch runtime records in the trace (Kineto's ROCTRACER_MAX_EVENTS counts them with the kernels)."""
    return sum(1 for e in t["runtime"] if e.get("name", "").startswith(LAUNCH_CALLS))


def range_args_missing(t):
    """(Inductor Triton launch ranges, ranges without kernel_file, ranges without kernel_hash, template kernels)."""
    ck = [e for e in t["cpu"] if e["name"].startswith("triton_")]
    nofile = sum(1 for e in ck if not e.get("args", {}).get("kernel_file"))
    nohash = sum(1 for e in ck if not e.get("args", {}).get("kernel_hash"))
    tem = sorted({e["name"] for e in ck if e["name"].startswith("triton_tem_")})
    return len(ck), nofile, nohash, tem


def range_args_check(t, out):
    n, nofile, nohash, tem = range_args_missing(t)
    if n and (nofile or nohash):
        out.append(
            (
                "inductor_range_args_missing",
                f"{nofile} of {n} Inductor launch ranges without kernel_file, {nohash} "
                f"without kernel_hash" + (f" (templates: {','.join(tem)[:80]})" if tem else ""),
            )
        )


def check_device(case, t, kv, out):
    """Kernel records must carry the torch device the work ran on; in the device cases also the same number as the
    memory events and deviceProperties of the same trace (known defect: kernels get the node index under a mask)."""
    want = kv.get("torch_device", "0")
    devs = sorted({str(e.get("args", {}).get("device")) for e in t["kernels"]})
    if devs != [want]:
        out.append(
            (
                "device_index_not_torch_index",
                f"kernel device {','.join(devs)}, torch device cuda:{want} " f"({kv.get('_mask') or mask_env()})",
            )
        )
    if not case.startswith("device_label"):
        return
    mdev = sorted({str(e["args"].get("Device Id")) for e in t["mem"]})
    pids = sorted({str(p.get("id")) for p in t["props"]})
    if not mdev:
        out.append(("memory_events_missing", "profile_memory=True but no GPU [memory] event in the trace"))
    elif devs != mdev or any(d not in pids for d in devs):
        out.append(
            (
                "kernel_device_not_memory_device",
                f"kernel device {','.join(devs)}, memory events Device Id "
                f"{','.join(mdev)}, deviceProperties ids {','.join(pids) or '-'}, "
                f"torch device cuda:{want} ({kv.get('_mask') or mask_env()})",
            )
        )


def check_tprof(case, mode, t, kv, out):
    if case == "memsnap":  # no kernels in its window on purpose
        return
    if not t["kernels"]:
        out.append(
            (
                "tprof_gpu_empty_with_proton" if "proton" in mode else "tprof_gpu_empty",
                "torch.profiler recorded 0 GPU kernels",
            )
        )
        return
    kd = sorted({e["name"] for e in t["kernels"] if has_kd(e["name"])})
    if kd:
        out.append(
            (
                "kernel_name_kd_suffix",
                f"{len(kd)} of {len(t['per_name'])} kernel names end in .kd or [clone .kd], "
                f"e.g. {kd[0][:50]}...{kd[0][-14:]}",
            )
        )
    if case != "collective":
        check_device(case, t, kv, out)
    n = 5000 if case == "limit" else N
    bad = multiples(t["per_name"], n)
    if bad and case != "collective" and mode != "tprof_limit":
        out.append(
            ("tprof_count_not_multiple", ",".join(f"{k[:40]}={v}" for k, v in list(bad.items())[:4]) + f" (n={n})")
        )
    if case == "eager" and len(t["copies"]) != 2 * N:
        out.append(("tprof_copies", f"{len(t['copies'])} memcpy records, expected {2 * N}"))
    if case == "markers":
        rf = sum(1 for e in t["cpu"] if e["name"] == "rpo:rf")
        ga = sum(1 for e in t["gpu_ann"] if e["name"] == "rpo:rf")
        if rf != N or ga != N:
            out.append(("tprof_markers", f"record_function ranges {rf}, GPU annotations {ga}, expected {N}"))
    if case.startswith("compile"):
        gk = [e for e in t["kernels"] if strip_kd(e["name"]).startswith("triton_")]
        ck = [e for e in t["cpu"] if e["name"].startswith("triton_")]
        if not gk:
            out.append(("tprof_no_triton_kernels", "no Inductor Triton kernel in the window"))
        elif case != "compile_graphs":
            if collections.Counter(strip_kd(e["name"]) for e in gk) != collections.Counter(e["name"] for e in ck):
                out.append(("inductor_ranges_mismatch", f"{len(ck)} Inductor launch ranges, {len(gk)} Triton kernels"))
            range_args_check(t, out)
            corr = {
                e.get("args", {}).get("correlation")
                for e in t["runtime"]
                if e["name"].startswith("hipModuleLaunchKernel")
            }
            unc = sum(1 for e in gk if e.get("args", {}).get("correlation") not in corr)
            if unc:
                out.append(
                    (
                        "triton_kernel_uncorrelated",
                        f"{unc} of {len(gk)} Triton kernels not linked to hipModuleLaunchKernel",
                    )
                )
        if case == "compile_graphs":
            gl = sum(1 for e in t["runtime"] if e["name"] == "hipGraphLaunch")
            if gl != N:
                out.append(("graph_launches", f"{gl} hipGraphLaunch records, expected {N}"))
    if case == "triton_jit" and t["per_name"].get("add_kernel", 0) != N:
        out.append(("tprof_triton_jit", f"add_kernel {t['per_name'].get('add_kernel', 0)}, expected {N}"))
    if case == "limit":
        got = len(t["kernels"])
        if mode == "tprof_limit" and got < 5000:
            warned = re.search(r"(?i)max.?events|terminat|dropp|buffer (is )?full|data lost", kv.get("_log", ""))
            if not warned:
                lc = launch_calls(t)
                out.append(
                    (
                        "kineto_limit_silent",
                        f"{got} of 5000 kernels and {lc} launch-call records in the trace "
                        f"({got + lc} records), no warning at the default Kineto log level "
                        f"(ROCTRACER_MAX_EVENTS=2000 counts both; KINETO_LOG_LEVEL unset)",
                    )
                )
        elif mode == "tprof" and got != 5000:
            out.append(("tprof_kernels_lost", f"{got} of 5000 kernels with the default limit"))
    if case == "collective":
        coll = [e for e in t["kernels"] if re.search(r"(?i)nccl|rccl", e["name"])]
        ops = sum(
            1 for e in t["cpu"] if e["name"] in ("all_reduce", "nccl:all_reduce") and e.get("cat") == "user_annotation"
        )
        meta = sum(1 for e in coll if "Collective name" in e.get("args", {}))
        if ops != N or len(coll) != N:
            out.append(("tprof_collectives", f"all_reduce ranges {ops}, collective kernels {len(coll)}, expected {N}"))
        elif meta == 0:
            out.append(
                (
                    "collective_metadata_missing",
                    f"none of {len(coll)} collective kernels carries the collective " f"metadata (record_param_comms)",
                )
            )


def check_rp(case, mode, rps, kv, out, ref_rp):
    if not rps or not any(o["window"] for o in rps):
        out.append(("rocprofv3_no_window", "no rpo:window marker range in the rocprofv3 output"))
        return
    for i, o in enumerate(rps):
        tag = f"process {i}: " if len(rps) > 1 else ""
        if mode == "rocprofv3_pcs":
            rows = o["pcs"]
            ids = {r["Dispatch_Id"] for r in o["all_kernels"] if strip_kd(r["Kernel_Name"]) == "add_kernel"}
            own = [r for r in rows if r["Dispatch_Id"] in ids]
            dec = sum(1 for r in own if r["Instruction"])
            if len(own) < 100 or dec < 0.9 * len(own):
                out.append(
                    (
                        "pcs_not_decoded",
                        f"{tag}{len(rows)} samples, {len(own)} in add_kernel dispatches, " f"{dec} of those decoded",
                    )
                )
            continue
        if case == "memsnap":  # the window holds no kernels on purpose; the snapshot is checked by the workload
            continue
        if not o["kernels"]:
            chk = (
                "rocprofv3_lost_kernels_after_proton"
                if mode.startswith("rocprofv3_proton")
                else "rocprofv3_window_empty"
            )
            out.append((chk, f"{tag}0 kernels in the window ({len(o['all_kernels'])} in the whole run)"))
            continue
        bad = multiples(o["per_name"], 5000 if case == "limit" else N)
        if bad and case not in ("memsnap", "exec_trace", "exec_trace_autotune"):
            out.append(
                ("rocprofv3_count_not_multiple", tag + ",".join(f"{k[:40]}={v}" for k, v in list(bad.items())[:4]))
            )
        if mode.startswith("rocprofv3_proton") and ref_rp and o["per_name"] != ref_rp[0]["per_name"]:
            out.append(
                (
                    "rocprofv3_lost_kernels_after_proton",
                    f"{sum(o['per_name'].values())} kernels in the window, "
                    f"{sum(ref_rp[0]['per_name'].values())} without Proton",
                )
            )
        if case == "eager" and len(o["copies"]) != 2 * N:
            out.append(("rocprofv3_copies", f"{len(o['copies'])} copy records in the window, expected {2 * N}"))
        if case == "markers":
            nv = sum(1 for r in o["markers"] if r["Function"] == "rpo:nvtx")
            if nv != N:
                out.append(("rocprofv3_markers", f"{nv} rpo:nvtx ranges, expected {N}"))
        if case == "triton_jit" and o["per_name"].get("add_kernel", 0) != N:
            out.append(("rocprofv3_triton_jit", f"add_kernel {o['per_name'].get('add_kernel', 0)}, expected {N}"))
        if case == "collective":
            c = sum(v for k, v in o["per_name"].items() if re.search(r"(?i)nccl|rccl", k))
            if c != N:
                out.append(("rocprofv3_collectives", f"{tag}{c} collective kernels in the window, expected {N}"))


def check_proton(case, mode, pr, out):
    if pr is None:
        out.append(("proton_no_file", "no proton.hatchet written"))
        return
    if "unreadable" in pr:
        out.append(("proton_file_unreadable", pr["unreadable"]))
        return
    total = sum(pr["per_name"].values())
    if total == 0:
        out.append(("proton_no_data", f"{pr['nodes']} kernel nodes, every count empty"))
        return
    bad = multiples(pr["per_name"], N)
    if bad:
        out.append(("proton_count_wrong", ",".join(f"{k[:40]}={v}" for k, v in list(bad.items())[:4])))
    if case == "triton_jit" and pr["per_name"].get("add_kernel", 0) != N:
        out.append(("proton_triton_jit", f"add_kernel {pr['per_name'].get('add_kernel', 0)}, expected {N}"))


def checks(case, mode, r, ref_rp):
    out = []
    kv = dict(r["kv"], _log=r["log"], _mask=r.get("mask", ""))
    if r["rc"] == 124:
        return [("hang", "no exit within 1,200 s")]
    if case == "memsnap_async":
        if r["rc"] != 0:
            out.append(("memsnap_async_crash", f"rc{r['rc']}: neither a snapshot nor a clear error"))
        return out
    if kv.get("ok") == "1" and r["rc"] != 0:
        tail = " ".join(x.strip() for x in r["log"].splitlines()[-3:])[:160]
        # the late-import exit abort only with its signature (SIGABRT with std::out_of_range); any other exit is new
        sig = r["rc"] in ABORT_RCS and OUT_OF_RANGE.search(r["log"])
        out.append(
            (
                "crash_at_exit" if sig else "exit_failed_after_completion",
                f"rc{r['rc']} after the case completed: {tail}",
            )
        )
    elif r["rc"] != 0 or kv.get("ok") != "1":
        out.append(("workload_failed", f"rc{r['rc']} " + " ".join(f"{k}={v}" for k, v in r["kv"].items())))
        if not r["kv"]:
            return out
    if case.startswith("exec_trace") and kv.get("et_triton_with_kernel_file") != kv.get("et_triton_nodes"):
        out.append(
            (
                "et_kernel_file_missing",
                f"{kv.get('et_triton_with_kernel_file')} of {kv.get('et_triton_nodes')} "
                f"Triton nodes in the execution trace name their kernel file (templates "
                f"{kv.get('et_template_with_kernel_file', '-')} of "
                f"{kv.get('et_template_nodes', '-')})",
            )
        )
    if case.startswith("exec_trace"):  # the same profile's launch ranges (tprof.json next to et.json)
        t = read_tprof(r["dir"])
        if t and "unreadable" not in t:
            range_args_check(t, out)
    if case == "triton_jit" and kv.get("hook") == "1" and kv.get("hook_launches") != str(N):
        out.append(("triton_hook_count", f"launch hook saw {kv.get('hook_launches')} launches, expected {N}"))
    if "tprof" in mode:
        t = read_tprof(r["dir"])
        if t is None:
            out.append(("tprof_no_trace", "no torch.profiler trace written"))
        elif "unreadable" in t:
            out.append(("tprof_trace_unreadable", t["unreadable"]))
        else:
            check_tprof(case, mode, t, kv, out)
    if MODES[mode][0] is not None:
        check_rp(case, mode, read_rp(r["dir"]), kv, out, ref_rp)
    if "proton" in mode and MODES[mode][1].get("TORCH_FEATURES_PROTON") != "import":
        check_proton(case, mode, read_proton(r["dir"]), out)
    return out


def cross_tool(case, res):
    """torch.profiler and rocprofv3 count the same kernels in the window (separate runs, same work)."""
    if "tprof" not in res or "rocprofv3" not in res:
        return []
    t = read_tprof(res["tprof"]["dir"])
    rps = read_rp(res["rocprofv3"]["dir"])
    if not t or not t.get("kernels") or not rps or not rps[0]["kernels"]:
        return []
    a, b = t["per_name"], rps[0]["per_name"]
    if case == "collective":
        a = collections.Counter({k: v for k, v in a.items() if re.search(r"(?i)nccl|rccl", k)})
        b = collections.Counter({k: v for k, v in b.items() if re.search(r"(?i)nccl|rccl", k)})
    if a != b:
        diff = sorted(set(a) | set(b), key=lambda k: -abs(a.get(k, 0) - b.get(k, 0)))[:3]
        return [
            (
                "tools_disagree",
                ", ".join(f"{k[:40]}: torch.profiler {a.get(k, 0)} rocprofv3 {b.get(k, 0)}" for k in diff),
            )
        ]
    return []


def proton_available():
    r = subprocess.run([PY, "-c", "import triton.profiler"], capture_output=True, text=True)
    return r.returncode == 0


def main():
    if not WORKLOAD.exists():
        verdict("INFRA_ERROR", {"reason": "workload_missing"})
    r = subprocess.run(
        [PY, "-c", "import torch; assert torch.cuda.is_available(); print(torch.__version__)"],
        capture_output=True,
        text=True,
    )
    if r.returncode:
        verdict("SKIP_UNSUPPORTED", {"reason": f"pytorch_with_gpu_not_available({PY})"})
    log(f"torch {r.stdout.strip()} n={N}")
    OUT.mkdir(parents=True, exist_ok=True)
    want_c = os.environ.get("ROCM_TEST_PROFILER_FEATURES_CASES")
    want_m = os.environ.get("ROCM_TEST_PROFILER_FEATURES_MODES")
    has_proton = proton_available()
    has_pcs = hw_supports("pcs_host_trap")
    _, g2 = gpus()
    skipped = []
    new, known, infos, ran = [], [], [], 0
    ran_pairs: set = set()
    renumbered = renumber_mask() and (not want_c or "device_label_renumbered" in want_c.split(","))
    if not device_check_discriminates():
        if renumbered:
            infos.append("device_label_check=node_gpu_0_shown_by_device_label_renumbered")
            log(
                f"INFO the GPU under test is node GPU 0 ({mask_env()}): only device_label_renumbered "
                f"(ROCR_VISIBLE_DEVICES={renumber_mask()[0]}) can show the device-label defect"
            )
        else:
            infos.append("device_label_check=cannot_show_the_device_label_defect_on_node_gpu_0")
            log(
                f"INFO the GPU under test is node GPU 0 ({mask_env()}) and no second GPU is given: the torch device "
                f"label check cannot show the device-label defect"
            )
    for case, (_, _, modes) in CASES.items():
        if want_c and case not in want_c.split(","):
            continue
        if case == "collective" and not g2:
            skipped.append(f"{case}:needs_second_gpu")
            continue
        if case == "device_label_renumbered" and not renumber_mask():
            skipped.append(f"{case}:needs_a_second_GPU")
            continue
        res = {}
        for mode in modes:
            if mode != "none" and want_m and mode not in want_m.split(","):
                continue
            if "proton" in mode and not has_proton:
                skipped.append(f"{case}/{mode}:no_triton_profiler")
                continue
            if mode == "rocprofv3_pcs" and not has_pcs:
                skipped.append(f"{case}/{mode}:no_pc_sampling_on_this_gpu")
                continue
            res[mode] = run(case, mode)
            ran += 1
            rr = res[mode]
            log(
                f"{case:16} {mode:16} rc={rr['rc']} wall={rr['wall']:.1f}s "
                + " ".join(f"{k}={v}" for k, v in rr["kv"].items())
            )
        if (
            "none" in res
            and case not in ("memsnap_async", "exec_trace_autotune")
            and (res["none"]["rc"] != 0 or res["none"]["kv"].get("ok") != "1")
        ):
            verdict(
                "INFRA_ERROR",
                {
                    "reason": "reference_run_failed",
                    "case": case,
                    "detail": " ".join(f"{k}={v}" for k, v in res["none"]["kv"].items()) or f"rc{res['none']['rc']}",
                },
            )
        ran_pairs.update((case, m) for m in res if m != "none" or case in ("memsnap_async", "exec_trace_autotune"))
        ref_rp = read_rp(res["rocprofv3"]["dir"]) if "rocprofv3" in res else None
        for m in [
            m
            for m in res
            if m == "rocprofv3_pcs" and res[m]["rc"] != 0 and not res[m]["kv"] and PCS_REFUSED in res[m]["log"]
        ]:
            skipped.append(f"{case}/{m}:pc_sampling_held_by_another_process")
            del res[m]
        found = [
            (m, c, d)
            for m in res
            if m != "none" or case in ("memsnap_async", "exec_trace_autotune")
            for c, d in checks(case, m, res[m], ref_rp)
        ]
        found += [("tprof+rocprofv3", c, d) for c, d in cross_tool(case, res)]
        for m, c, d in found:
            k = KNOWN.get(c)
            tag = (k[1] if k and m in k[0] else "") or clock_gap_tag(c, m)
            item = f"{case}/{m}:{c}" + (f"({tag})" if tag else "")
            (known if tag else new).append(item)
            log(f"{'KNOWN' if tag else 'DEFECT'} {case}/{m}: {c}: {d}" + (f" [known: {tag}]" if tag else ""))
        if case == "compile_autotune" and "rocprofv3" in res:
            rps = read_rp(res["rocprofv3"]["dir"])
            if rps:
                extra = len(rps[0]["all_kernels"]) - len(rps[0]["kernels"])
                infos.append(f"autotune_kernels_outside_window={extra}")
                log(
                    f"INFO compile_autotune: {extra} kernels outside the window (warm-up incl. autotuning), "
                    "none inside it"
                )
        if case in ("compile_autotune", "exec_trace_autotune"):
            for m in [m for m in ("tprof", "none") if m in res]:
                t = read_tprof(res[m]["dir"])
                if t and "unreadable" not in t:
                    tem = range_args_missing(t)[3]
                    infos.append(f"{case}_{m}_template_kernels={len(tem)}")
                    if not tem:
                        log(
                            f"INFO {case}/{m}: Inductor chose no Triton GEMM template (triton_tem_*): the "
                            "kernel_file / "
                            f"kernel_hash checks cannot show the missing kernel_file defect here"
                        )
        if case == "limit":
            for m in [m for m in ("tprof", "tprof_limit") if m in res]:
                t = read_tprof(res[m]["dir"])
                if t and "unreadable" not in t:
                    k, lc = len(t["kernels"]), launch_calls(t)
                    infos.append(f"limit_{m}_kernels={k}_launch_calls={lc}")
                    log(
                        f"INFO limit/{m}: {k} kernel and {lc} launch-call records ({k + lc}; 5,000 launches"
                        + (", ROCTRACER_MAX_EVENTS=2000 counts both)" if m == "tprof_limit" else ")")
                    )
        if os.environ.get("ROCM_TEST_PROFILER_KEEP_OUTPUTS") != "1":
            shutil.rmtree(OUT / case, ignore_errors=True)
    # the device-label defect shows only when the torch index differs from the node index (a mask that renumbers the
    # GPU); the template defect only when Inductor chose a Triton GEMM template
    rules = [
        (None, ms, key)
        for ms, key in KNOWN.values()
        if key not in ("tprof_device_index", "inductor_kernel_file_missing")
    ]
    if device_check_discriminates():
        rules.append((None, {"tprof", "proton_tprof", "tprof_limit"}, "tprof_device_index"))
    else:
        rules.append(("device_label_renumbered", {"tprof"}, "tprof_device_index"))
    if any(re.search(r"template_kernels=[1-9]", x) for x in infos):
        rules += [(None, ms, key) for ms, key in KNOWN.values() if key == "inductor_kernel_file_missing"]
    chk = checked_keys(ran_pairs, rules)
    ev = {"runs": ran, "defects_new": len(new), "defects_known": len(known)}
    if skipped:
        ev["skipped"] = ",".join(skipped)[:300]
    if infos:
        ev["info"] = ",".join(infos)
    if new:
        verdict("FAIL", ev, new=new, known=known, checked=chk)
    if known:
        verdict("FAIL", ev, known=known, checked=chk)
    if any("pc_sampling_held_by_another_process" in s for s in skipped):
        verdict("INCONCLUSIVE", dict(ev, reason="pc_sampling_held_by_another_process"))
    if ran == 0:
        verdict("SKIP_UNSUPPORTED", dict(ev, reason="nothing_to_run"))
    verdict("PASS", ev, checked=chk)


if __name__ == "__main__":
    main()

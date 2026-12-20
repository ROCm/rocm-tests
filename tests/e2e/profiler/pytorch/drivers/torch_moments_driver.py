# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
# ruff: noqa: C901 - the checks of each configuration stay in one function, in the order the scenario defines

"""torch.profiler started and stopped at chosen moments of a PyTorch workload, and a live attach at the same moments.

torch_profiler_moments.py has 8 cases, each with a defined moment: while torch.compile is compiling, inside an
open CUDA-graph capture, with a 256 MiB all_reduce in flight (2 ranks), while DataLoader workers feed the GPU, with a
~2 s kernel still running at stop, from another thread while the main thread launches (add_, and index_add_ with an
atomicAdd kernel), and collection toggled off and on during graph replays. The two other-thread cases lose launches in
only part of the runs, so they run ROCM_TEST_PROFILER_REPEATS times (default 10) in none, tprof and
tprof_attach_ready; a
loss in any run of either mode counts, and a mode without a loss is reported as "not reproduced in N runs". Modes:
  none                no profiler (the reference: results, wall time)
  tprof               torch.profiler starts and stops at the moments
  tprof_attach_ready  the same in a process started with ROCP_TOOL_ATTACH=1 (attach support requested)
  attach              attach-ready, and rocprofv3 --attach --kernel-trace attaches at the moment (node attach session)

Checks: the case's own result, hang or crash; under torch.profiler the expected number of traces, GPU kernels in each
and the case's kernels (Triton kernels after the compile, graph replays, collective kernels, the in-flight kernel, the
toggled-off replays absent); the stop time; under attach support the attach thread; under attach the attach status and
the records of the session; wall time against the reference (change, not a defect). Known findings are tagged.

  python3 torch_moments_driver.py <out_dir> <python>
Environment: ROCR_VISIBLE_DEVICES, PROFILER_TEST_GPU2 (second GPU for the collective case), ROCPROFV3,
ROCM_TEST_PROFILER_MOMENTS_CASES / ROCM_TEST_PROFILER_MOMENTS_MODES (comma lists), ROCM_TEST_PROFILER_REPEATS.
"""

import collections
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

from _driver_common import checked_keys, clock_gap_tag, log, no_core, norm_kernel, parse_case as parse, setup, verdict
import attach_session  # the node helper's (PROFILER_TEST_NODE_HELPER on sys.path)
import privileged

OUT = Path(sys.argv[1])
WORKLOAD = Path(__file__).resolve().parent / "torch_profiler_moments.py"
PY = sys.argv[2] if len(sys.argv) > 2 else sys.executable
RPV3 = os.environ.get("ROCPROFV3") or shutil.which("rocprofv3") or "rocprofv3"
TEST = setup("rpo_363_torch_profiler_moments")
MODES = {
    "none": {"TORCH_MOMENTS_MODE": "none"},
    "tprof": {"TORCH_MOMENTS_MODE": "tprof"},
    "tprof_attach_ready": {"TORCH_MOMENTS_MODE": "tprof", "ROCP_TOOL_ATTACH": "1"},
    "attach": {"TORCH_MOMENTS_MODE": "attach"},
}
KNOWN = {
    "attach_refused": ({"attach"}, "pytorch_no_attach_thread"),
    "attach_support_missing": ({"tprof_attach_ready", "attach"}, "pytorch_no_attach_thread"),
}
# launches from another thread are lost (or a synchronize hangs) while the profiler context starts and stops
REPEAT_CASES = ("other_thread", "other_thread_atomic")
REPEAT_MODES = ("none", "tprof", "tprof_attach_ready")
KNOWN_CASE = {
    (c, k): ({"tprof", "tprof_attach_ready"}, "profiler_start_stop_other_thread")
    for c in REPEAT_CASES
    for k in ("wrong_result", "hang")
}
CHANGE_ONLY = {
    "slower": "profiling cost",
    "slow_stop": "profiler stop latency",
    "in_flight_kernel_dropped": "Kineto drops kernels still running at stop (by design)",
}


def cmd_for(case, app):
    c = [PY, str(WORKLOAD), case, str(app)]
    if case == "collective":
        port = str(29500 + os.getpid() % 2000)
        return [PY, "-m", "torch.distributed.run", "--nproc_per_node", "2", "--master_port", port, "--no-python", *c]
    return c


def run(case, mode, rep=None):
    name = mode if rep is None else f"{mode}_{rep}"
    d = OUT / case / name
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    env = dict(
        os.environ,
        HSA_DISABLE_COREDUMP_ON_EXCEPTION="1",
        PYTHONDONTWRITEBYTECODE="1",
        TORCHINDUCTOR_CACHE_DIR=str(OUT / "inductor"),
        TRITON_CACHE_DIR=str(OUT / "triton"),
        **MODES[mode],
    )
    if case == "collective":
        g1 = (os.environ.get("ROCR_VISIBLE_DEVICES") or "0").split(",")[0]
        env["ROCR_VISIBLE_DEVICES"] = f"{g1},{os.environ.get('PROFILER_TEST_GPU2', '')}".rstrip(",")
    if mode == "attach":
        r = attach_session.run_with_attach(
            cmd_for(case, d / "app"), env, d, RPV3, ["--kernel-trace"], timeout=900, preexec_fn=no_core
        )
        if r["attach_status"] is None and re.search(r"^sudo: ", r["txt"], re.M):
            verdict("INFRA_ERROR", {"reason": "sudo_failed_during_the_run", "case": case})
        txt = r["txt"] + "\n==== attacher ====\n" + r.get("attacher_txt", "")
        out = dict(
            rc=r["rc"],
            wall=r["wall"],
            txt=txt,
            kv=parse(txt),
            dir=d,
            attach_status=r["attach_status"],
            attach_msg=r["attach_msg"],
            session_kernels=sum(r["kernels"].values()),
            detach_ok=r["detach_ok"],
            detach_s=r.get("detach_s"),
        )
    else:
        t0 = time.time()
        p = subprocess.Popen(
            cmd_for(case, d / "app"),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
            preexec_fn=no_core,
        )
        try:
            txt, _ = p.communicate(timeout=900)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            txt, _ = p.communicate()
            rc = 124
        out = dict(rc=rc, wall=time.time() - t0, txt=txt, kv=parse(txt), dir=d)
    (OUT / case / f"{name}.log").write_text(out["txt"])
    return out


def traces(d):
    """Per exported trace: Counter of GPU kernel names (descriptor suffix removed); None for a file that is not valid
    JSON (cut by a crash)."""
    res = []
    for f in sorted((d / "app").glob("tprof_*.json")):
        try:
            with open(f) as fh:
                ev = json.load(fh).get("traceEvents", [])
        except ValueError:
            res.append(None)
            continue
        res.append(collections.Counter(norm_kernel(e["name"]) for e in ev if e.get("cat") == "kernel"))
    return res


def checks(case, mode, r, ref):
    g, out = r["kv"], []
    if r["rc"] == 124 or g.get("hang") == "1":
        return [("hang", f"rc{r['rc']}")]
    if mode == "attach":
        if r.get("attach_status") is None:
            out.append(("attach_not_reached", "the case never reached its moment"))
        elif r["attach_status"] != 0:
            out.append(("attach_refused", f"status {r['attach_status']}: {r.get('attach_msg', '')}"))
        else:
            if r.get("detach_ok") is False:
                out.append(("detach_failed", f"no successful detach at the end moment ({r.get('detach_s')} s)"))
            if not r.get("session_kernels"):
                out.append(("session_empty", "attached and detached, but the session has no kernel records"))
    if mode in ("tprof_attach_ready", "attach") and g.get("attach_thread") == "0":
        out.append(("attach_support_missing", "ROCP_TOOL_ATTACH=1 but no rocp-bg-attach thread"))
    if not g:
        return [*out, ("crash", f"rc{r['rc']}" + (f" (signal {-r['rc']})" if r["rc"] < 0 else ""))]
    if g.get("errors", "0") != "0":  # a call raised: the counter cannot be judged
        out.append(("api_error", f"{g['errors']} failed calls, first {g.get('first_error')}"))
    elif g.get("ok") != "1":
        out.append(("wrong_result", " ".join(f"{k}={v}" for k, v in g.items() if k not in ("mode",))))
    elif r["rc"] != 0:
        out.append(
            (
                "crash_at_exit",
                f"rc{r['rc']}"
                + (f" (signal {-r['rc']})" if r["rc"] < 0 else "")
                + " after the case reported its result",
            )
        )
    if case == "graph_capture" and g.get("captured") == "0" and ref["kv"].get("captured") == "1":
        out.append(
            (
                "capture_broken",
                f"the CUDA-graph capture failed ({g.get('capture_error')}) when the profiler " f"started inside it",
            )
        )
    if mode.startswith("tprof"):
        tr = traces(r["dir"])
        if None in tr:
            out.append(("trace_unreadable", f"{tr.count(None)} of {len(tr)} torch.profiler traces are not valid JSON"))
            tr = [t for t in tr if t is not None]
        want = int(g.get("expect_traces", "1"))
        if len(tr) != want:
            out.append(("traces_missing", f"{len(tr)} traces, expected {want}"))
        empty = sum(1 for t in tr if not t)
        if empty:
            out.append(("tprof_gpu_empty", f"{empty} of {len(tr)} traces have no GPU kernels"))
        allk = sum(tr, collections.Counter())
        if case == "compile_running":
            tri = sum(v for k, v in allk.items() if k.startswith("triton_"))
            if tri < int(g.get("expect_calls", 20)):
                out.append(("compiled_kernels_missing", f"{tri} Triton kernels after the compile, expected >= 20"))
        if case == "collective":
            coll = sum(v for k, v in allk.items() if re.search(r"(?i)nccl|rccl", k))
            if coll < 10:
                out.append(("collective_kernels_missing", f"{coll} collective kernels, expected >= 10 (11 issued)"))
        if case == "kernel_in_flight" and allk.get("spin", 0) == 0:
            out.append(("in_flight_kernel_dropped", "the kernel still running at stop is not in the trace"))
        if case == "graph_capture" and g.get("captured") == "1" and sum(allk.values()) < 10:
            out.append(("replays_missing", f"{sum(allk.values())} kernels in the trace for 10 graph replays"))
        if case == "toggle_replay" and tr:
            n, per = sum(allk.values()), len(allk)
            r["toggle_info"] = f"{n} kernels ({per} per replay) for 100 replays with 30 toggled off"
            if n != per * int(g.get("collected_replays", 70)):
                out.append(("toggle_not_honoured", f"{n} kernels, expected {per} x {g.get('collected_replays', 70)}"))
        if float(g.get("max_stop_s", 0)) > 5:
            out.append(("slow_stop", f"profiler stop took {g.get('max_stop_s')} s"))
    if r["wall"] > 2 * ref["wall"] + 10:
        out.append(("slower", f"{r['wall']:.1f} s against {ref['wall']:.1f} s"))
    return out


def known_tag(case, check, mode, kv):
    """Finding a check matches, or "". A refused attach is the known defect only when the process has no attach
    thread."""
    k = KNOWN_CASE.get((case, check)) or KNOWN.get(check)
    tag = (k[1] if k and mode in k[0] else "") or clock_gap_tag(check, mode)
    if check == "attach_refused" and kv.get("attach_thread") != "0":
        return ""
    return tag


def aggregate(per_run):
    """Checks over repeated runs of one case and mode: each check once, with the runs it failed in and the first
    detail."""
    n, seen = len(per_run), {}
    for i, found in enumerate(per_run):
        for check, detail in found:
            seen.setdefault(check, [0, i, detail])[0] += 1
    if n == 1:
        return [(c, d) for c, (_, _, d) in seen.items()]
    return [(c, f"{k} of {n} runs; first (run {i + 1}): {d}") for c, (k, i, d) in seen.items()]


def main():
    rr = subprocess.run(
        [PY, "-c", "import torch; assert torch.cuda.is_available(); print(torch.__version__)"],
        capture_output=True,
        text=True,
    )
    if rr.returncode:
        verdict("SKIP_UNSUPPORTED", {"reason": f"pytorch_with_gpu_not_available({PY})"})
    log(f"torch {rr.stdout.strip()}")
    OUT.mkdir(parents=True, exist_ok=True)
    cases = subprocess.run([PY, str(WORKLOAD), "list"], capture_output=True, text=True).stdout.split()
    want_c = os.environ.get("ROCM_TEST_PROFILER_MOMENTS_CASES")
    want_m = os.environ.get("ROCM_TEST_PROFILER_MOMENTS_MODES")
    cases = [c for c in cases if not want_c or c in want_c.split(",")]
    if not cases:
        verdict("INFRA_ERROR", {"reason": "no_cases(workload_list_or_ROCM_TEST_PROFILER_MOMENTS_CASES)"})
    modes = ["none"] + [m for m in MODES if m != "none" and (not want_m or m in want_m.split(","))]
    skipped, new, known, allowed, not_reproduced = [], [], [], [], []
    ran: set = set()
    repeats = max(1, int(os.environ.get("ROCM_TEST_PROFILER_REPEATS", "10")))
    if "attach" in modes and attach_session.need_sudo() and not privileged.sudo_n_ok():
        modes.remove("attach")
        skipped.append("attach:needs_root_or_passwordless_sudo")
    denied = attach_session.ptrace_denied() if "attach" in modes else ""
    if denied:
        modes.remove("attach")
        skipped.append("attach:ptrace_refused")
        log(f"attach mode: skipped ({denied})")
    for case in cases:
        if case == "collective" and not os.environ.get("PROFILER_TEST_GPU2"):
            skipped.append("collective:needs_a_second_GPU")
            continue
        res = {}
        ran.update((case, m) for m in modes[1:])
        for mode in modes:
            reps = repeats if case in REPEAT_CASES and mode in REPEAT_MODES else 1
            res[mode] = [run(case, mode, rep=i if reps > 1 else None) for i in range(reps)]
            for i, x in enumerate(res[mode]):
                extra = (
                    f" attach_status={x.get('attach_status')} session_kernels={x.get('session_kernels')}"
                    if mode == "attach"
                    else ""
                )
                log(
                    f"{case:18} {mode:20}"
                    + (f" run {i + 1}" if reps > 1 else "")
                    + f" rc={x['rc']} wall={x['wall']:.1f}s "
                    + " ".join(f"{k}={v}" for k, v in x["kv"].items())
                    + extra
                )
        ref = res["none"][0]
        for i, x in enumerate(res["none"]):
            if x["rc"] != 0 or x["kv"].get("ok") != "1":
                verdict(
                    "INFRA_ERROR",
                    {
                        "reason": "reference_run_failed",
                        "case": case,
                        "run": i + 1,
                        "detail": " ".join(f"{k}={v}" for k, v in x["kv"].items()) or f"rc{x['rc']}",
                    },
                )
        for mode in modes[1:]:
            found = aggregate([checks(case, mode, x, ref) for x in res[mode]])
            if len(res[mode]) > 1 and not any(c in ("wrong_result", "hang") for c, _ in found):
                not_reproduced.append(f"{case}/{mode}:{len(res[mode])}")
                log(
                    f"INFO {case}/{mode}: no lost launch and no hang in {len(res[mode])} runs (the other-thread "
                    f"loss not reproduced in "
                    f"{len(res[mode])} runs)"
                )
            for check, detail in found:
                tag = known_tag(case, check, mode, res[mode][0]["kv"])
                item = f"{case}/{mode}:{check}" + (f"({tag})" if tag else "")
                if check in CHANGE_ONLY:
                    allowed.append(item)
                    log(f"CHANGE ({CHANGE_ONLY[check]}) {case}/{mode}: {check}: {detail}")
                else:
                    (known if tag else new).append(item)
                    log(
                        f"{'KNOWN' if tag else 'DEFECT'} {case}/{mode}: {check}: {detail}"
                        + (f" [known: {tag}]" if tag else "")
                    )
            if res[mode][0].get("toggle_info"):
                log(f"INFO {case}/{mode}: {res[mode][0]['toggle_info']}")
        if os.environ.get("ROCM_TEST_PROFILER_KEEP_OUTPUTS") != "1":
            shutil.rmtree(OUT / case, ignore_errors=True)
    ev = {
        "cases": len(cases),
        "modes": len(modes) - 1,
        "defects_new": len(new),
        "defects_known": len(known),
        "allowed_changes": len(allowed),
        "repeats": repeats,
    }
    if skipped:
        ev["skipped"] = ",".join(skipped)
    if not_reproduced:
        ev["not_reproduced"] = ",".join(not_reproduced)
    rules = [(c, ms, key) for (c, _check), (ms, key) in KNOWN_CASE.items()]
    rules += [(None, ms, key) for ms, key in KNOWN.values()]
    chk = checked_keys(ran, rules)
    if new:
        verdict("FAIL", ev, new=new, known=known, reported=allowed, checked=chk)
    if known:
        verdict("FAIL", ev, known=known, reported=allowed, checked=chk)
    verdict("PASS", ev, reported=allowed, checked=chk)


if __name__ == "__main__":
    main()

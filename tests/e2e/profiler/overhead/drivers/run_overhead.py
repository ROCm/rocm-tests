#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Measure rocprofv3 overhead: baseline vs profiled runs of the same workload.

Examples:
    ./run_overhead.py --list
    ./run_overhead.py -w launch_bound gemm -m baseline kernel sys sys_inline -r 5
    ./run_overhead.py -w transformer_train -P transformer_train.layers=12 -r 7

For each workload, every round runs the baseline and each profiler mode once,
in a shuffled order, so clock/thermal drift spreads evenly across modes.
Each process run is reduced to the median of its steady-state iteration
times; overhead is the ratio of run medians with a bootstrap CI over runs.

Exit status: 0 all gated modes PASS (or report-only), 1 a FAIL / crash /
correctness / trace-validation failure, 2 INCONCLUSIVE with --strict.
"""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from typing import Any

SUITE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SUITE_DIR))

import _node_helper_path  # noqa: E402 - puts the node_helper directory on sys.path
import procs  # noqa: E402
from rocprof_overhead import rocprof_log, stats, trace_check  # noqa: E402
from rocprof_overhead.modes import DEFAULT_MODES, MODES, NO_SDK, Mode, get_modes  # noqa: E402

NODE_HELPER = _node_helper_path.HELPER

WORKLOAD_NAMES = ["launch_bound", "gemm", "transformer_train", "memcpy", "hip_graph"]
DEFAULT_WORKLOADS = ["launch_bound", "hip_graph", "gemm", "transformer_train"]
# Microbenchmarks are worst cases by construction; their overhead is characterised
# (added µs per unit) but only application-like workloads are gated by default.
GATED_WORKLOADS = {"gemm", "transformer_train"}
KERNEL_TRACING_FLAGS = {"--kernel-trace", "--sys-trace"}
# a kernel-tracing mode may hold this fraction fewer kernels per measured iteration than the mode with the most (the
# measured iterations launch the same kernels in every mode)
KERNEL_LOSS_TOL = 0.01


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-w", "--workloads", nargs="+", default=DEFAULT_WORKLOADS, choices=WORKLOAD_NAMES)
    ap.add_argument("-m", "--modes", nargs="+", default=DEFAULT_MODES, choices=sorted(MODES))
    ap.add_argument("-r", "--repeats", type=int, default=5, help="process runs per (workload, mode)")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("-P", "--param", action="append", default=[], help="workload parameter, workload.key=value")
    ap.add_argument(
        "--threshold",
        action="append",
        default=[],
        help="override a threshold, [workload:]mode=pct ('none' = report-only); "
        "a workload-qualified override also gates a report-only workload",
    )
    ap.add_argument(
        "--iter-markers", action="store_true", help="per-iteration roctx ranges in every run (baseline included)"
    )
    ap.add_argument("--output-format", nargs="+", default=["rocpd"])
    ap.add_argument("--rocprofv3", default=shutil.which("rocprofv3") or "rocprofv3")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for every run")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds per process run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-traces", action="store_true")
    ap.add_argument("--strict", action="store_true", help="exit 2 on INCONCLUSIVE")
    ap.add_argument(
        "-o", "--output-dir", type=Path, default=SUITE_DIR / "results" / datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    ap.add_argument("--list", action="store_true", help="list workloads and modes, then exit")
    ap.add_argument(
        "--from-runs",
        type=Path,
        help="re-aggregate an existing runs.jsonl (e.g. with new thresholds); "
        "writes the summary next to it unless -o is given",
    )
    return ap.parse_args(argv)


def kv_list(items: list[str], what: str) -> dict[str, str]:
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"{what} expects key=value, got {item!r}")
        out[key] = value
    return out


def workload_params(items: list[str]) -> dict[str, list[str]]:
    per: dict[str, list[str]] = {}
    for key, value in kv_list(items, "--param").items():
        wl, sep, name = key.partition(".")
        if not sep:
            raise SystemExit(f"--param expects workload.key=value, got {key!r}")
        per.setdefault(wl, []).append(f"{name}={value}")
    return per


def thresholds(items: list[str]) -> dict[str, float | None]:
    return {k: (None if v.lower() == "none" else float(v)) for k, v in kv_list(items, "--threshold").items()}


def threshold_for(workload: str, mode: Mode, overrides: dict[str, float | None]):
    key = f"{workload}:{mode.id}"
    if key in overrides:
        return overrides[key]
    if workload not in GATED_WORKLOADS:
        return None
    return overrides.get(mode.id, mode.threshold_pct)


def build_cmd(args, mode: Mode, workload: str, params: list[str], run_dir: Path) -> list[str]:
    child = [
        args.python,
        "-m",
        "rocprof_overhead.workload_runner",
        "--workload",
        workload,
        "--warmup",
        str(args.warmup),
        "--iters",
        str(args.iters),
        "--device",
        str(args.device),
        "--json-out",
        str(run_dir / "result.json"),
    ]
    for p in params:
        child += ["--param", p]
    if args.iter_markers:
        child.append("--iter-markers")
    if not mode.profiled:
        return child
    return [
        args.rocprofv3,
        *mode.flags,
        "-d",
        str(run_dir / "trace"),
        "-o",
        "run",
        "--output-format",
        *args.output_format,
        "--",
        *child,
    ]


REAP_LIMIT_S = 60.0  # a process stuck in the driver (D state) after the time-out kill is not waited for longer


def run_process(cmd: list[str], env: dict[str, str], log_path: Path, timeout: int) -> tuple[int, float, dict, bool]:
    """Run cmd in the run directory (rocprofv3 --pmc drops scratch files in the cwd) under the node helper's bounded run
    (own session, the whole process tree killed at the time-out and when the command exits, a leader stuck in the
    driver after the kill not waited for beyond REAP_LIMIT_S); return (exit_code, wall_s, usage, timed_out): exit code
    negative for a signal, -9 after the time-out; usage {user_s, sys_s, maxrss_kb}."""
    r = procs.run_bounded(
        cmd, env=env, log_path=log_path, timeout=timeout, cwd=log_path.parent, reap_limit=REAP_LIMIT_S
    )
    if r["unreaped"]:
        with open(log_path, "a", encoding="utf-8") as log:
            log.write(f"\n[run_overhead] pid {r['unreaped']} did not exit after SIGKILL (uninterruptible)\n")
    rc = -9 if r["timed_out"] else (128 - r["rc"] if r["rc"] > 128 else r["rc"])
    return rc, float(r["wall_s"]), {k: r[k] for k in ("user_s", "sys_s", "maxrss_kb")}, bool(r["timed_out"])


def summarize_result(res: dict[str, Any]) -> dict[str, Any]:
    return {
        "host_median_s": stats.run_steady_median(res["host_s"]),
        "gpu_median_s": stats.run_steady_median(res["gpu_s"]),
        "units_per_iter": res["units"][0] if res["units"] else None,
        "unit": res["unit"],
        "setup_s": res["setup_s"],
        "warmup_s": res["warmup_s"],
        "measure_s": res["measure_s"],
        "correct": res["correct"],
        "correctness_error": res["correctness_error"],
        "extra": res["extra"],
        "env": res["env"],
    }


def execute(  # noqa: C901 - one run: launch, result, trace checks
    args, mode: Mode, workload: str, params: list[str], round_idx: int, base_env: dict[str, str]
) -> dict[str, Any]:
    run_dir = args.output_dir / workload / mode.id / f"run{round_idx:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    env = dict(base_env)
    env.update(mode.env)
    cmd = build_cmd(args, mode, workload, params, run_dir)
    result_path = run_dir / "result.json"
    result_path.unlink(missing_ok=True)  # an output directory reused from an earlier run must not supply a result
    if mode.profiled:
        shutil.rmtree(run_dir / "trace", ignore_errors=True)
    code, wall, ru, timed_out = run_process(cmd, env, run_dir / "console.log", args.timeout)
    rec: dict[str, Any] = {
        "workload": workload,
        "mode": mode.id,
        "round": round_idx,
        "exit_code": code,
        "timed_out": timed_out,
        "wall_s": wall,
        "peak_rss_kb": ru["maxrss_kb"],
        "user_s": ru["user_s"],
        "sys_s": ru["sys_s"],
        "cmd": cmd,
        "problems": [],
    }
    if result_path.exists():
        try:
            rec["result"] = summarize_result(json.loads(result_path.read_text()))
        except (ValueError, KeyError) as e:  # cut off by a crash while writing, or no measured iterations
            rec["problems"].append(f"unreadable result.json ({e.__class__.__name__})")
        else:
            if not rec["result"]["correct"]:
                rec["problems"].append(f"correctness: {rec['result']['correctness_error']}")
    else:
        rec["problems"].append("no result.json (crash or timeout)")
    if code != 0:
        rec["problems"].append(f"exit code {code}" + (" (timeout)" if timed_out else ""))

    if mode.profiled:
        log = rocprof_log.parse((run_dir / "console.log").read_text(errors="replace"))
        rec["rocprof"] = log.to_dict()
        rec["queue_path_expected"] = mode.queue_path
        rec["queue_path_match"] = log.matches(mode.queue_path)
        trace_dir = run_dir / "trace"
        if mode.needs_trace_check:
            tc = trace_check.check(trace_dir) if trace_dir.exists() else None
            rec["trace"] = tc
            traces_kernels = bool(KERNEL_TRACING_FLAGS & set(mode.flags))
            # kernels the measured iterations launched, for workloads whose unit is one kernel dispatch
            res = rec.get("result") or {}
            want = (res.get("units_per_iter") or 0) * args.iters if res.get("unit") == "kernels" else 0
            if tc is None:
                rec["problems"].append("no trace output found")
            elif tc.get("error"):
                rec["problems"].append(f"trace unreadable: {tc['error']}")
            elif traces_kernels and not tc.get("kernels_total"):
                rec["problems"].append("kernel tracing enabled but no kernel records")
            elif "--marker-trace" in mode.flags and tc.get("marker_window_found") is False:
                rec["problems"].append(f"roctx range {trace_check.MEASURE_RANGE} missing")
            elif traces_kernels and tc.get("marker_window_found") and not tc.get("kernels_in_window"):
                rec["problems"].append(f"no kernel records inside {trace_check.MEASURE_RANGE}")
            elif traces_kernels and want and tc.get("kernels_in_window") is not None and tc["kernels_in_window"] < want:
                rec["problems"].append(
                    f"kernel records lost: {tc['kernels_in_window']} of {int(want)} " f"in {trace_check.MEASURE_RANGE}"
                )
        if not args.keep_traces and trace_dir.exists():
            shutil.rmtree(trace_dir, ignore_errors=True)
    return rec


def aggregate(  # noqa: C901 - per-mode statistics and evidence
    args, workload: str, modes: list[Mode], runs: list[dict[str, Any]], overrides: dict[str, float | None]
) -> dict[str, Any]:
    def ok_runs(mode_id):
        return [r for r in runs if r["mode"] == mode_id and "result" in r and not r["problems"]]

    def med_of(rs, getter):
        vals = [getter(r) for r in rs]
        vals = [v for v in vals if v is not None]
        return stats.median(vals) if vals else None

    base = ok_runs("baseline")
    all_base = [r for r in runs if r["mode"] == "baseline"]
    base_problems = sorted({p for r in all_base for p in r["problems"]})
    out: dict[str, Any] = {"workload": workload, "modes": {}}
    if len(base) < 2:
        out["error"] = f"only {len(base)} usable baseline runs" + (
            f" ({'; '.join(base_problems)})" if base_problems else ""
        )
        return out
    base_host = [r["result"]["host_median_s"] for r in base]
    base_gpu = [r["result"]["gpu_median_s"] for r in base]
    base_wall = med_of(base, lambda r: r["wall_s"])
    base_rss = med_of(base, lambda r: r["peak_rss_kb"])
    base_setup = med_of(base, lambda r: r["result"]["setup_s"])
    base_cpu = med_of(base, lambda r: r.get("user_s", 0.0) + r.get("sys_s", 0.0))
    out["baseline"] = {
        "runs": len(base),
        "host_median_s": stats.median(base_host),
        "host_rel_mad_pct": stats.mad(base_host) / stats.median(base_host) * 100,
        "unit": base[0]["result"]["unit"],
        "units_per_iter": base[0]["result"]["units_per_iter"],
        "wall_s": base_wall,
        "peak_rss_kb": base_rss,
        "cpu_s": base_cpu,
        "failed_runs": len(all_base) - len(base),
        "problems": base_problems,
    }

    for mode in modes:
        if mode.is_baseline:
            continue
        all_runs = [r for r in runs if r["mode"] == mode.id]
        good = ok_runs(mode.id)
        entry: dict[str, Any] = {
            "description": mode.description,
            "flags": mode.flags,
            "runs": len(all_runs),
            "usable_runs": len(good),
            "problems": sorted({p for r in all_runs for p in r["problems"]}),
        }
        if len(good) >= 2 and mode.id == NO_SDK:
            # always-loaded cost (tier T0b): plain PyTorch, which loads rocprofiler-sdk through Kineto, against the
            # same runs without the SDK; the no-SDK runs are the reference side
            threshold = threshold_for(workload, mode, overrides)
            cmp_host = stats.compare([r["result"]["host_median_s"] for r in good], base_host, threshold, seed=args.seed)
            entry["iteration_time"] = cmp_host.to_dict()
            entry["verdict"] = cmp_host.verdict
            entry["no_sdk_median_s"] = cmp_host.baseline_median
        elif len(good) >= 2:
            threshold = threshold_for(workload, mode, overrides)
            cmp_host = stats.compare(base_host, [r["result"]["host_median_s"] for r in good], threshold, seed=args.seed)
            cmp_gpu = stats.compare(base_gpu, [r["result"]["gpu_median_s"] for r in good], None, seed=args.seed)
            entry["iteration_time"] = cmp_host.to_dict()
            entry["gpu_event_time"] = cmp_gpu.to_dict()
            entry["verdict"] = cmp_host.verdict
            units = out["baseline"]["units_per_iter"]
            if units:
                entry["added_us_per_unit"] = (cmp_host.profiled_median - cmp_host.baseline_median) / units * 1e6
            wall = med_of(good, lambda r: r["wall_s"])
            entry["wall_overhead_pct"] = stats.overhead_pct(base_wall, wall)
            entry["setup_overhead_pct"] = stats.overhead_pct(base_setup, med_of(good, lambda r: r["result"]["setup_s"]))
            entry["peak_rss_delta_mb"] = (med_of(good, lambda r: r["peak_rss_kb"]) - base_rss) / 1024
            entry["cpu_s"] = med_of(good, lambda r: r.get("user_s", 0.0) + r.get("sys_s", 0.0))
            entry["cpu_overhead_pct"] = stats.overhead_pct(base_cpu, entry["cpu_s"]) if base_cpu else None
            entry["rocprof_phases_s"] = {
                k: med_of(good, lambda r, k=k: r.get("rocprof", {}).get("phases_s", {}).get(k))
                for k in ("tool_initialization", "output_generation", "tool_finalization")
            }
            in_window = med_of(good, lambda r: (r.get("trace") or {}).get("kernels_in_window"))
            if in_window is not None:
                entry["trace_kernels_per_iter"] = in_window / args.iters
                entry["trace_gpu_busy_frac"] = med_of(
                    good, lambda r: (r.get("trace") or {}).get("gpu_busy_frac_in_window")
                )
            matches = {r.get("queue_path_match") for r in good}
            entry["queue_path_expected"] = mode.queue_path
            entry["queue_path_observed"] = sorted(
                {r.get("rocprof", {}).get("observed_queue_path") for r in good} - {None}
            )
            entry["queue_path_as_expected"] = None if matches == {None} else matches == {True}
        else:
            entry["problems"].append(f"only {len(good)} usable runs")
        if entry["problems"]:
            entry["verdict"] = stats.FAIL
        out["modes"][mode.id] = entry
    kernel_loss_across_modes(out["modes"])
    ref = (out["modes"].get(NO_SDK) or {}).get("no_sdk_median_s")
    if ref:
        out["baseline"]["vs_no_sdk_overhead_pct"] = stats.overhead_pct(ref, out["baseline"]["host_median_s"])
        for mode_id, e in out["modes"].items():
            pm = e.get("iteration_time", {}).get("profiled_median")
            if mode_id != NO_SDK and pm:
                e["vs_no_sdk_overhead_pct"] = stats.overhead_pct(ref, pm)
    return out


def kernel_loss_across_modes(modes: dict[str, dict[str, Any]]) -> None:
    """Every kernel-tracing mode must hold the kernels per measured iteration of the mode with the most (the measured
    iterations launch the same kernels whatever traces them), for every workload, not only those whose unit is one
    kernel: a mode with fewer than (1 - KERNEL_LOSS_TOL) of them lost records and FAILs."""
    per = {
        m: e["trace_kernels_per_iter"]
        for m, e in modes.items()
        if e.get("trace_kernels_per_iter") is not None and KERNEL_TRACING_FLAGS & set(e.get("flags") or [])
    }
    if not per:
        return
    top = max(per, key=lambda m: per[m])
    for m, k in per.items():
        if per[top] > 0 and k < (1 - KERNEL_LOSS_TOL) * per[top]:
            modes[m]["problems"].append(
                f"kernel records lost: {k:.1f} per iteration in {trace_check.MEASURE_RANGE} against {per[top]:.1f} "
                f"under {top}"
            )
            modes[m]["verdict"] = stats.FAIL


def _fmt(v, spec=".1f", suffix=""):
    return "-" if v is None else f"{v:{spec}}{suffix}"


def write_markdown(path: Path, meta: dict[str, Any], summaries: list[dict[str, Any]]) -> None:
    lines = [
        "# rocprofv3 overhead results",
        "",
        f"- host: `{meta['host']}`  device: `{meta['device_name']}`  "
        f"torch: `{meta['torch']}`  hip: `{meta['hip']}`",
        f"- rocprofv3: `{meta['rocprofv3_version']}`",
        f"- repeats: {meta['repeats']}  warmup: {meta['warmup']}  iters: {meta['iters']}",
        "",
    ]
    for s in summaries:
        lines.append(f"## {s['workload']}")
        if "error" in s:
            lines += ["", f"**{s['error']}**", ""]
            continue
        b = s["baseline"]
        lines += [
            "",
            f"Baseline iteration: {b['host_median_s'] * 1e3:.3f} ms "
            f"(run-to-run MAD {b['host_rel_mad_pct']:.2f}%), "
            f"{b['units_per_iter']} {b['unit']}/iter, wall {b['wall_s']:.1f} s"
            + (
                f"; {b['failed_runs']} baseline run(s) dropped: {'; '.join(b['problems'])}"
                if b.get("failed_runs")
                else ""
            )
            + (
                f"; {b['vs_no_sdk_overhead_pct']:+.2f}% against no SDK (ROCPROFILER_REGISTER_ENABLED=0)"
                if b.get("vs_no_sdk_overhead_pct") is not None
                else ""
            ),
            "",
            f"| mode | verdict | iter overhead | 95% CI | added µs/{b['unit']} "
            "| GPU-event overhead | wall overhead | CPU overhead "
            "| finalize s | RSS +MB | queue path (exp/obs) | trace kernels/iter | notes |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for mode_id, e in s["modes"].items():
            it = e.get("iteration_time", {})
            gpu = e.get("gpu_event_time", {})
            ci = it.get("ci_pct")
            notes = list(e.get("problems", []))
            if e.get("queue_path_as_expected") is False:
                notes.append("queue path differs from expectation")
            if e.get("vs_no_sdk_overhead_pct") is not None:
                notes.append(f"vs no SDK {e['vs_no_sdk_overhead_pct']:+.2f}%")
            lines.append(
                f"| {mode_id} | {e.get('verdict')} | {_fmt(it.get('overhead_pct'), '+.2f', '%')} "
                f"| {f'[{ci[0]:+.1f}, {ci[1]:+.1f}]%' if ci else '-'} "
                f"| {_fmt(e.get('added_us_per_unit'), '+.3g')} "
                f"| {_fmt(gpu.get('overhead_pct'), '+.2f', '%')} "
                f"| {_fmt(e.get('wall_overhead_pct'), '+.1f', '%')} "
                f"| {_fmt(e.get('cpu_overhead_pct'), '+.1f', '%')} "
                f"| {_fmt((e.get('rocprof_phases_s') or {}).get('tool_finalization'), '.2f')} "
                f"| {_fmt(e.get('peak_rss_delta_mb'), '.0f')} "
                f"| {e.get('queue_path_expected') or '-'}/"
                f"{','.join(e.get('queue_path_observed') or []) or '-'} "
                f"| {_fmt(e.get('trace_kernels_per_iter'), '.0f')} "
                f"| {'; '.join(notes)} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def rocprofv3_version(binary: str) -> str:
    try:
        out = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=60)
        text = (out.stdout or out.stderr).strip().splitlines()
        return " | ".join(t.strip() for t in text[:3]) if text else "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable"


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.list:
        for name in WORKLOAD_NAMES:
            print(f"workload  {name}")
        for mode in MODES.values():
            print(f"mode      {mode.id:20s} thr={mode.threshold_pct}  {' '.join(mode.flags)}")
        return 0

    args.output_dir = args.output_dir.resolve()
    overrides = thresholds(args.threshold)
    if args.from_runs:
        return resummarize(args, overrides)
    modes = get_modes(args.modes)
    params = workload_params(args.param)
    base_env = os.environ.copy()
    base_env.update(kv_list(args.env, "--env"))
    base_env["PYTHONPATH"] = os.pathsep.join(
        [str(SUITE_DIR)] + ([base_env["PYTHONPATH"]] if base_env.get("PYTHONPATH") else [])
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs_path = args.output_dir / "runs.jsonl"
    runs_path.write_text("")  # this invocation's runs only (--from-runs re-reads the file)
    for old in ("summary.json", "summary.md"):  # a crash must not leave an earlier run's summary to be read
        (args.output_dir / old).unlink(missing_ok=True)
    rng = random.Random(args.seed)  # nosec B311 - seeded run order, not a secret

    summaries, all_runs = [], []
    for workload in args.workloads:
        wl_runs = []
        for round_idx in range(args.repeats):
            order = list(modes)
            rng.shuffle(order)
            for mode in order:
                # a line at every run start: a hung run then stops at --timeout, before a stall watcher on this
                # script's output stops the whole measurement
                print(
                    f"[{workload}] round {round_idx + 1}/{args.repeats} {mode.id:18s} start (limit {args.timeout} s)",
                    flush=True,
                )
                rec = execute(args, mode, workload, params.get(workload, []), round_idx, base_env)
                wl_runs.append(rec)
                with open(runs_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                host = rec.get("result", {}).get("host_median_s")
                print(
                    f"[{workload}] round {round_idx + 1}/{args.repeats} {mode.id:18s} "
                    f"iter={_fmt(host and host * 1e3, '.3f', ' ms')} wall={rec['wall_s']:.1f}s"
                    + (f"  PROBLEMS: {rec['problems']}" if rec["problems"] else ""),
                    flush=True,
                )
        all_runs += wl_runs
        summaries.append(aggregate(args, workload, modes, wl_runs, overrides))

    meta = make_meta(args, all_runs, modes, rocprofv3_version(args.rocprofv3))
    return finish(args, meta, summaries)


def make_meta(args, runs, modes, version) -> dict[str, Any]:
    first = next((r["result"]["env"] for r in runs if "result" in r), {})
    return {
        "host": first.get("host"),
        "device_name": first.get("device_name"),
        "torch": first.get("torch"),
        "hip": first.get("hip"),
        "rocprofv3": args.rocprofv3,
        "rocprofv3_version": version,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "iters": args.iters,
        "modes": [m.id for m in modes],
        "argv": sys.argv,
    }


def resummarize(args, overrides) -> int:
    runs = [json.loads(line) for line in args.from_runs.read_text().splitlines() if line]
    if not runs:
        raise SystemExit(f"no runs in {args.from_runs}")
    if "-o" not in sys.argv and "--output-dir" not in sys.argv:
        args.output_dir = args.from_runs.parent
    old = args.from_runs.parent / "summary.json"
    old_meta = json.loads(old.read_text())["meta"] if old.exists() else {}
    for key in ("warmup", "iters"):
        if key in old_meta:
            setattr(args, key, old_meta[key])
    args.repeats = max(r["round"] for r in runs) + 1
    workloads = list(dict.fromkeys(r["workload"] for r in runs))
    modes = get_modes(list(dict.fromkeys(r["mode"] for r in runs)))
    summaries = [aggregate(args, wl, modes, [r for r in runs if r["workload"] == wl], overrides) for wl in workloads]
    meta = make_meta(args, runs, modes, old_meta.get("rocprofv3_version", "unknown"))
    return finish(args, meta, summaries)


def finish(args, meta, summaries) -> int:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps({"meta": meta, "workloads": summaries}, indent=1), encoding="utf-8"
    )
    write_markdown(args.output_dir / "summary.md", meta, summaries)
    print((args.output_dir / "summary.md").read_text())

    verdicts = [e.get("verdict") for s in summaries for e in s.get("modes", {}).values()]
    if any("error" in s for s in summaries) or stats.FAIL in verdicts:
        return 1
    if args.strict and stats.INCONCLUSIVE in verdicts:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

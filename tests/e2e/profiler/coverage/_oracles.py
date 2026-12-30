# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Oracles of the feature-coverage cases: each judges one driver's console text.

An oracle returns ``(verdict, evidence)``: verdict PASS, FAIL, INCONCLUSIVE, SKIP_UNSUPPORTED, SKIP_NO_TOOL or
INFRA_ERROR; evidence a dict. A failure that is a known product defect is listed in ``evidence["known"]`` as
``"<key>:<detail>"`` (keys of the sub-area's known-defect table); a failure that is not is named in
``evidence["new"]``; a finding that is not judged goes to ``evidence["reported"]``.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
import re
import statistics

from tests.common.profiler.node_helper.exit_status import crash_blocks, judge_exits
from tests.common.profiler.node_helper.refusal import refusal_outcome
from tests.e2e.profiler._constants import SIGNAL_POOL_RELEASE

KV = re.compile(r"([A-Za-z_][\w.\-]*)=(\[[^\]]*\]|'[^']*'|\S+)")
SPM_BUDGET = "spm_budget"


def kv(line: str) -> dict:
    d: dict = {}
    for k, v in KV.findall(line):
        v = v.strip("'")
        try:
            d[k] = int(v)
        except ValueError:
            try:
                d[k] = float(v.rstrip("%s"))
            except ValueError:
                d[k] = v
    return d


def rows(text: str, prefix: str) -> list[tuple[str, dict]]:
    return [(ln, kv(ln)) for ln in text.splitlines() if ln.startswith(prefix)]


def med(xs):
    xs = [x for x in xs if isinstance(x, int | float)]
    return statistics.median(xs) if xs else None


def none_found(what: str):
    return "INFRA_ERROR", {"reason": f"no_{what}_lines_in_output"}


def known(ev: dict, key: str, detail: str = "") -> dict:
    """Record a known product defect (key of the known-defect table) in the evidence."""
    ev.setdefault("known", []).append(f"{key}:{detail}" if detail else key)
    return ev


def checked(ev: dict, *keys: str) -> dict:
    """Known-defect keys whose check ran in this run (the verdict's mark_checked)."""
    ev.setdefault("checked", []).extend(k for k in keys if k)
    return ev


def not_applicable(ev: dict, key: str, why: str) -> dict:
    """A known defect that cannot occur in this run (the verdict's mark_not_applicable)."""
    ev.setdefault("not_applicable", {})[key] = why
    return ev


def reported(ev: dict, note: str) -> dict:
    ev.setdefault("reported", []).append(note)
    return ev


def add_new(ev: dict, item: str) -> dict:
    """Append one new finding to ``ev["new"]`` (comma-separated)."""
    ev["new"] = f"{ev['new']},{item}" if ev.get("new") else item
    return ev


def rc_of(d: dict) -> int | None:
    """A driver line's ``rc=`` as an int; None when the line has none (the run gave no exit status)."""
    rc = d.get("rc")
    return rc if isinstance(rc, int) else None


def exits(ev: dict, runs: list[dict]) -> str:
    """Judge the exit status of *runs* by the one rule (node_helper.exit_status; each dict holds judge_exit's keyword
    arguments plus ``rc``): a failed profiled run is a finding in ``ev`` (known only on the defect's signature, else
    new); returns the INFRA_ERROR reason of failed unprofiled runs ('' when there is none)."""
    rep = judge_exits(runs)
    for c in rep.findings:
        item = f"{c.where}:{c.check}({c.detail})".replace(" ", "_")
        if c.known:
            known(ev, c.known, item)
        else:
            add_new(ev, item)
    return rep.control_reason


# ----------------------------------------------------------------------------- feature matrix (feat_matrix.py)
# Each case lists (config, regexes that must all match its line, or "refuse" for a clean refusal, "summary" / "stream"
# for the summary-file configs).
# a thread-trace file with data: the driver prints each .att file's size rounded up to KB, so an empty file is 0KB
ATT_NONEMPTY = r"\.att:[1-9]\d*KB"
# --kernel-rename: feat_app's kernels carry the names of the ROCTx ranges they ran in (database: renamed=phase:n/...;
# CSV: phase_*=n in kernels[]): 1,000 k_compute in phase_compute, 50 k_scratch in phase_scratch, 100 in phase_events
RENAMED = [
    rf"(?:renamed=\S*|kernels\[[^\]]*){p}[:=]{n}(?!\d)"
    for p, n in (("phase_compute", 1000), ("phase_scratch", 50), ("phase_events", 100))
]
FEAT: dict[str, dict] = {
    "fc_01": {
        "kt": [r"k_compute=1100", r"k_graph=800"],
        "hip": [r"HIP_COMPILER_API", r"HIP_RUNTIME_API"],
        "hip_runtime": [r"HIP_RUNTIME_API"],
        "hip_compiler": [r"HIP_COMPILER_API"],
        "hsa": [r"HSA_CORE_API", r"HSA_AMD_EXT_API"],
        "hsa_parts": [r"HSA_CORE_API"],
        "marker": [r"MARKER_CORE_RANGE_API:7"],
        "copy": [r"memory_copies=400"],
        "alloc": [r"memory_allocations=[1-9]"],
        "scratch": [r"scratch_memory=[1-9]"],
        "graph": [r"k_graph=800", r"graph_launches=50"],
        "event": [r"k_compute=1100", r"hip_events=100"],
        "runtime": [r"HIP_RUNTIME_API", r"MARKER_CORE_RANGE_API:7", r"k_compute=1100"],
        "sys": [
            r"HIP_RUNTIME_API",
            r"HSA_CORE_API",
            r"MARKER_CORE_RANGE_API:7",
            r"memory_copies=400",
            r"k_compute=1100",
        ],
    },
    "fc_02": {"kfd": [r"KFD_"], "kfd_pages_xnack": [r"KFD_PAGE_FAULT"], "kfd_queue": [r"files\[[^\]]+\]"]},
    "fc_04": {
        "include": [r"kernels\[k_graph=800\]"],
        "exclude": [r"k_scratch=50", r"^(?!.*k_compute=)"],
        "iter_range": [r"k_compute=4\b"],
        "rename": [r"MARKER_CORE_RANGE_API:7", *RENAMED],
    },
    "fc_05": {
        "stats": "summary",
        "summary_groups": "summary",
        "summary_doc_name": "summary",
        "summary_stderr": "stream",
        "summary_default": "stream",
    },
    "cb_01": {"c_all_trace": [r"kernel_trace.csv:2160", r"memory_copy_trace.csv:400", r"marker_api_trace.csv:7"]},
    "cb_02": {
        "c_pmc_kt": [r"rocpd_pmc_event=[1-9]", r"memory_copies=400", r"k_compute=1100"],
        "c_pmc_sys": [r"rocpd_pmc_event=[1-9]", r"HIP_RUNTIME_API", r"k_compute=1100"],
        "c_pmc_marker_rename": [r"rocpd_pmc_event=[1-9]", r"MARKER", *RENAMED],
        "pmc_kreplay": [r"rocpd_pmc_event=[1-9]"],
    },
    "fc_06": {
        "pcs_100us": [r"pc_samples=[1-9]"],
        "pcs_1ms": [r"pc_samples=[1-9]"],
        "pcs_10ms": [r"pc_samples=[1-9]"],
        "pcs_stochastic": [r"pc_samples=[1-9]"],
    },
    "fc_08": {
        "att": [ATT_NONEMPTY, r"stats_ui_output_agent_\d+_dispatch_\d+\.csv:[1-9]"],
        "att_nodetail": [ATT_NONEMPTY],
        "att_perfcounters": [ATT_NONEMPTY],
    },
    "cb_03": {"c_pmc_period": [r"k_compute=1100"]},
    "cb_04": {
        "c_pcs_kt": [r"k_compute=1100", r"memory_copies=400"],
        "c_pcs_sys": [r"k_compute=1100", r"HIP_RUNTIME_API"],
    },
    "cb_05": {
        "c_att_kt": [ATT_NONEMPTY, r"memory_copies=400"],
        "c_att_pmc": [ATT_NONEMPTY, r"rocpd_pmc_event=[1-9]"],
    },
    "cb_06": {"c_spm_kt": [r"k_compute=1100"], "c_spm_pmc": "refuse", "c_spm_pcs": "refuse"},
    "fc_09": {
        "min_output": [r"k_compute=1100"],
        "process_sync": [r"k_compute=1100"],
        "no_signal": [r"k_compute=1100"],
        "output_config": [r"config.json"],
        "group_queue": [r"pftrace:[1-9]"],
    },
    # the system Perfetto backend needs the traced service (a node tool): its own case, BLOCKED without it
    "fc_09b": {"perfetto_system": [r"pftrace:[1-9]"]},
}

# Configs whose failure is a finding nobody has filed: reported, not judged, until it is filed or ruled out.
UNFILED: dict[str, dict[str, str]] = {
    "fc_02": {"kfd_queue": "--kfd-queue-trace --kfd-dropped-events-trace writes no output file"},
    "fc_08": {"att_perfcounters": "--att-perfcounters without --att-perfcounter-ctrl aborts the application"},
    "cb_07": {"two_v3_twice": "rocprofv3 inside rocprofv3: the inner session writes nothing"},
}


def count_re(p: str) -> str:
    """A pattern that ends in an exact count must not match a larger count ('k_compute=1100' vs 11000)."""
    return p + r"(?!\d)" if p[-1:].isdigit() else p


def skip_reason(names: list[str]) -> str:
    """Reason for configs the driver did not run: the GPU lacks the feature, or the boot's SPM budget is used."""
    if all(n == SPM_BUDGET for n in names):
        return "spm_session_budget_of_this_boot_used(ROCM_TEST_PROFILER_SPM_MAX)"
    return "not_on_this_gpu:" + ",".join(names)


def split_unfiled(sid: str, bad: list[str], ev: dict) -> list[str]:
    """Move failed configs listed in UNFILED[sid] out of bad into reported notes; returns the rest."""
    unf = UNFILED.get(sid, {})
    base = [b.split("(")[0].split(":")[0] for b in bad]
    for b in base:
        if b in unf:
            reported(ev, f"{b}: {unf[b]} (not judged)")
    return [b for b, x in zip(bad, base, strict=True) if x not in unf]


def _summary_cfg(d: dict, line: str) -> tuple[bool, str]:
    """--summary-output-file must land at the given path (also the how-to's bare 'filename'); ('', ok) or the known
    outcome 'summary_under_output_dir'."""
    ran = d.get("rc") == 0 and "done=True" in line
    at_path = isinstance(d.get("summary_bytes"), int) and d["summary_bytes"] > 0
    moved = bool(re.search(r"files\[[^\]]*(summary|_filename)\S*:[1-9]", line))
    if ran and not at_path and moved:
        return False, "summary_under_output_dir"
    return ran and at_path, ""


def _stream_cfg(d: dict, line: str) -> tuple[bool, str]:
    """Help and docs: the summary goes to stderr ('stderr', also the default)."""
    ran = d.get("rc") == 0 and "done=True" in line
    so, se = d.get("summary_rows_stdout"), d.get("summary_rows_stderr")
    if ran and isinstance(so, int) and so > 0 and se == 0:
        return False, "summary_on_stdout"
    return ran and isinstance(se, int) and se > 0 and so == 0, ""


def feat_oracle(sid: str) -> Callable:  # noqa: C901 - the oracle's branches live in f
    want = FEAT[sid]

    def f(text: str):  # noqa: C901 - one branch per config kind, as the driver prints them
        res = {ln.split()[1]: ln for ln in text.splitlines() if ln.startswith("feat ")}
        if not res:
            return none_found("feat")
        bad: list[str] = []
        ev: dict = {}
        kn: list[str] = []
        unsupported = [c for c in want if "skipped=unsupported(" in (res.get(c) or "")]
        if unsupported and len(unsupported) == len(want):
            names = [re.search(r"unsupported\((\w+)\)", res[c]).group(1) for c in unsupported]
            return ("SKIP_BLOCKED" if set(names) == {SPM_BUDGET} else "SKIP_UNSUPPORTED"), {
                "reason": skip_reason(names)
            }
        no_tool = [c for c in want if "skipped=no_tool(" in (res.get(c) or "")]
        if no_tool and len(no_tool) == len(want):
            return "SKIP_NO_TOOL", {"reason": re.search(r"no_tool\(([^)]*)\)", res[no_tool[0]]).group(1)}
        for cfg, pats in want.items():
            line = res.get(cfg)
            if line is None:
                bad.append(f"{cfg}:not_run")
                continue
            if "skipped=unsupported(" in line:
                ev[cfg] = "unsupported" if SPM_BUDGET not in line else "not_run(spm_session_budget)"
                continue
            if (
                "skipped=no_tool(" in line
            ):  # documented precondition missing on this host (traced for the system backend)
                ev[cfg] = "skipped:" + re.search(r"no_tool\(([^)]*)\)", line).group(1)
                continue
            d = kv(line)
            if pats == "refuse":  # the shared definition (node_helper/refusal.py); done=True: the program ran
                rc = d.get("rc")
                ok = refusal_outcome(rc if isinstance(rc, int) else None, line, program_ran="done=True" in line).refused
            elif pats in ("summary", "stream"):
                checked(ev, "summary_output_path")
                ok, outcome = (_summary_cfg if pats == "summary" else _stream_cfg)(d, line)
                if outcome:
                    ev[cfg] = outcome
                    kn.append(cfg)
                    continue
            else:
                ok = d.get("rc") == 0 and "done=True" in line and all(re.search(count_re(p), line) for p in pats)
            ev[cfg] = "ok" if ok else f"rc{d.get('rc')}"
            if not ok:
                first = re.search(r"first=(.{0,80})", line)
                bad.append(cfg + (f"({first.group(1).strip()[:60]})" if first else ""))
        if kn:
            moved = [c for c in kn if ev[c] == "summary_under_output_dir"]
            stdout = [c for c in kn if ev[c] == "summary_on_stdout"]
            parts = []
            if moved:
                parts.append(
                    "summary_written_under_the_output_directory_not_at_--summary-output-file:" + ",".join(moved)
                )
            if stdout:
                parts.append("stderr_summary_printed_on_stdout:" + ",".join(stdout))
            known(ev, "summary_output_path", "; ".join(parts))
        bad = split_unfiled(sid, bad, ev)
        if bad:
            ev["new"] = ";".join(bad)
        budget = [c for c in want if ev.get(c) == "not_run(spm_session_budget)"]
        if budget and not bad and not kn:  # a pass would claim configurations that never ran
            why = "configurations_not_run(" + skip_reason([SPM_BUDGET]) + "):" + ",".join(budget)
            return "INCONCLUSIVE", dict(ev, reason=why, failed="-")
        return ("PASS" if not bad and not kn else "FAIL"), dict(ev, failed=";".join(bad) or "-")

    return f


# ----------------------------------------------------------------------------- tools matrix (tools_matrix.py)
# Output a tools_matrix case must have produced besides exit 0 (feat_app: 1,100 k_compute launches).
TOOL_OUTPUT = {
    "rocpd_make": r"kernels\[[^\]]*k_compute=1100\b",
    "rocpd_make2": r"kernels\[[^\]]*k_compute=1100\b",
    "rocpd_csv": r"types=\[[^\]]*\bcsv:",
    "rocpd_pftrace": r"types=\[[^\]]*\bpftrace:",
    "rocpd_merge": r"kernels\[[^\]]*k_compute=2200\b",
    "rs_trace": r"kernels\[[^\]]*k_compute=1100\b",
    "rs_run_instrumented": r"kernels\[[^\]]*k_compute=1100\b",
    "rc_default": r"types=\[[^\]]*\bcsv:",
    "rc_roofline": r"types=\[[^\]]*\bcsv:",
    "rc_kernel_filter": r"types=\[[^\]]*\bcsv:",
    "rc_iter_mux": r"types=\[[^\]]*\bcsv:",
}


# Python modules ROCm's own tools ship (rocpd, ROCTx, AMD SMI under share/): missing = a broken install, a finding
ROCM_MODULES = frozenset({"rocpd", "roctx", "amdsmi", "rocprofiler_sdk"})
MISSING_MODULE = re.compile(r"No module named '([^']+)'|([A-Za-z0-9_]+) module not found|Failed to import the (amdsmi)")


def missing_module(line: str) -> str:
    """The top-level Python module a tool run could not import ('' when none)."""
    m = MISSING_MODULE.search(line)
    return next(g for g in m.groups() if g).split(".")[0] if m else ""


def tool_ok(n: str, line: str, two_tools: tuple[str, ...]) -> tuple[bool, str]:
    """(ok, state) of one tool run: exit 0 with its output (TOOL_OUTPUT; two sets of kernel records for a two-tool
    run); a two-tool run refused by the shared refusal rule is ok too ('refused')."""
    d = kv(line)
    ok, state = d.get("rc") == 0, f"rc{d.get('rc', 'NA')}"
    if ok and n in TOOL_OUTPUT and not re.search(TOOL_OUTPUT[n], line):
        ok, state = False, "rc0_no_output"
    if n in two_tools:
        if ok and len(re.findall(r"kernels\[[^\]]*k_compute=", line)) < 2:
            ok, state = False, "rc0_one_tool_recorded"
        elif not ok and refusal_outcome(rc_of(d), line, program_ran=(d.get("app_runs") or 0) > 0).refused:
            return True, "refused"
    return ok, "ok" if ok else state


def tools_oracle(names: tuple[str, ...], two_tools: tuple[str, ...] = (), sid: str = "") -> Callable:
    """tools_matrix runs: each judged tool must exit 0 with its output. A tool that could not import a third-party
    Python module (pandas, otf2, ...) is not judged and named; the case is BLOCKED only when no judged tool could run.
    A missing module that ROCm ships itself is a failure."""

    def f(text: str):
        res = {ln.split()[1]: ln for ln in text.splitlines() if ln.startswith("tool ")}
        if not res:
            return none_found("tool")
        bad: list[str] = []
        ev: dict = {}
        blocked: list[str] = []
        for n in names:
            line = res.get(n, "")
            ok, ev[n] = tool_ok(n, line, two_tools)
            if ev[n] == "refused":
                reported(ev, f"{n}: refused before the program ran (shared refusal rule)")
            mod = "" if ok else missing_module(line)
            if mod and mod not in ROCM_MODULES:
                blocked.append(f"{n}({mod})")
                ev[n] = f"not_run:python_module_missing:{mod}"
            elif not ok:
                bad.append(n + (f"(rocm_python_module_missing:{mod})" if mod else ""))
        bad = split_unfiled(sid, bad, ev)
        if blocked:
            reported(ev, "not run, third-party Python module missing: " + ",".join(blocked))
        if bad:
            return "FAIL", dict(ev, failed=",".join(bad), new=",".join(bad))
        if blocked and len(blocked) == len(names):
            return "SKIP_NO_TOOL", dict(ev, reason="python_module_missing:" + ",".join(blocked))
        return "PASS", ev

    return f


def tools_cost_oracle(names: tuple[str, ...]) -> Callable:
    """x_06: the tool runs judged as in tools_oracle, plus each run's wall time against the unprofiled program
    (``tool app_base``) reported as a ratio."""
    judge_tools = tools_oracle(names)

    def f(text: str):
        v, ev = judge_tools(text)
        base = next((kv(ln) for ln in text.splitlines() if ln.startswith("tool app_base ")), {})
        if base.get("rc") != 0 or not base.get("app_runs") or not isinstance(base.get("wall_s"), int | float):
            return "INFRA_ERROR", dict(ev, reason=f"unprofiled_program_run_failed(rc={base.get('rc', 'NA')})")
        ev["wall_s_unprofiled"] = base["wall_s"]
        for n in names:
            w = next((kv(ln).get("wall_s") for ln in text.splitlines() if ln.startswith(f"tool {n} ")), None)
            if ev.get(n) == "ok" and isinstance(w, int | float) and base["wall_s"] > 0:
                ev[f"{n}_wall_x"] = round(w / base["wall_s"], 1)
        return v, (dict(ev, kind="measurement") if v == "PASS" else ev)

    return f


# ----------------------------------------------------------------------------- batchD / batchE / l2legacy / batchG
def d_dur(text: str):
    r = rows(text, "dur ")
    if not r:
        return none_found("dur")
    ev: dict = {}
    for kern in ("a(20000)", "l(16)", "m(1024)"):
        sel = [(ln, d) for ln, d in r if f"kernel={kern}" in ln and d.get("rc") == 0]
        ev[f"{kern}_kt_us"] = med([d.get("median_us") for ln, d in sel if d.get("mode") == "kt"])
        ev[f"{kern}_sys_us"] = med([d.get("median_us") for ln, d in sel if d.get("mode") == "sys"])
    l2 = rows(text, "l2legacy ")
    if l2:
        for m in ("plain", "kt", "kt_legacy"):
            sel = [d for ln, d in l2 if d.get("mode") == m]
            why = l2_not_measured(text, sel)
            ev[f"l2_hit_{m}"] = f"not_measured({why})" if why else med([d.get("hit_rate") for d in sel])
    failed = [
        f"{d.get('kernel')}_{d.get('mode')}:rc{d.get('rc')}"
        for ln, d in r
        if d.get("mode") in ("kt", "sys") and (d.get("rc") != 0 or "median_us" not in d)
    ]
    if all(v is None for v in ev.values()):
        return "INFRA_ERROR", dict(ev, reason="no_duration_values")
    if failed:
        return "FAIL", dict(ev, failed=",".join(failed[:6]), new=",".join(failed[:6]))
    return "PASS", dict(ev, kind="measurement")


def l2_not_measured(text: str, sel: list[dict]) -> str:
    """Why the device session's L2 hit rate of one mode is no measurement ('' when it is): no run, a counter this GPU
    lacks, or a session that cannot see the workload's process (no CAP_PERFMON or CAP_SYS_ADMIN, so KFD refuses its
    device lock; or it counted under 5% of the line reads the kernel makes)."""
    if not sel:
        return "no_run"
    if any(d.get("TCC_HIT") == "NA" or d.get("TCC_MISS") == "NA" for d in sel):
        return "TCC_HIT_or_TCC_MISS_not_available_on_this_GPU"
    caps = next((kv(ln) for ln in text.splitlines() if ln.startswith("session_caps ")), {})
    if caps.get("perfmon") == 0 and caps.get("sys_admin") == 0:
        return "device_session_without_CAP_PERFMON_or_CAP_SYS_ADMIN(KFD_refuses_its_device_lock)"
    low = [
        f"{d['TCC_HIT'] + d['TCC_MISS']}_of_{d['expected_line_reads']}"
        for d in sel
        if all(isinstance(d.get(k), int) for k in ("TCC_HIT", "TCC_MISS", "expected_line_reads"))
        and d["TCC_HIT"] + d["TCC_MISS"] < 0.05 * d["expected_line_reads"]
    ]
    return f"device_session_counted_{low[0]}_line_reads" if low else ""


def g_tools(text: str):
    """ob_08: rocprofv3 traces kernels with the debug agent loaded as a second tool (the loader's record shows the
    agent library opened); a tool library that does not exist does not stop the program (exit 0 with and without
    HSA_TOOLS_REPORT_LOAD_FAILURE) and is reported with a 'failed to load' message when asked. No debug agent in the
    ROCm build under test: INFRA_ERROR (a component of --rock-dir, the missing-tool rule)."""
    r = rows(text, "tools ")
    if not r:
        return none_found("tools")
    gone = next((d for ln, d in r if "debug_agent_missing" in ln), None)
    if gone is not None:
        return "INFRA_ERROR", {
            "reason": f"debug_agent_library_missing_from_the_ROCm_under_test({gone.get('lib', '?')})"
        }
    both = next((d for ln, d in r if "debug_agent" in ln), {})
    miss = next((ln for ln, d in r if "missing_tool" in ln), "")
    m_rc = re.search(r"missing_tool rc=(-?\d+)", miss)
    r_rc = re.search(r"with_report rc=(-?\d+)", miss)
    ev: dict = {
        "kernels_with_debug_agent": both.get("kernels"),
        "debug_agent_loaded": both.get("agent_loaded"),
        "missing_lib_reported": "failed to load" in miss,
    }
    if not both or not miss:
        return "INFRA_ERROR", dict(ev, reason="no_line_for:" + ("debug_agent" if not both else "missing_tool"))
    exits(
        ev,
        [
            {"rc": rc_of(both), "profiled": True, "where": "debug_agent+rocprofv3"},
            {"rc": int(m_rc.group(1)) if m_rc else None, "profiled": True, "where": "missing_tool_library"},
            {"rc": int(r_rc.group(1)) if r_rc else None, "profiled": True, "where": "missing_tool_library_reported"},
        ],
    )
    if rc_of(both) == 0 and not (both.get("kernels") or 0) > 0:
        add_new(ev, "no_kernel_records_with_the_debug_agent")
    if rc_of(both) == 0 and not (both.get("agent_loaded") or 0) > 0:
        add_new(ev, "debug_agent_not_loaded")
    if "failed to load" not in miss:
        add_new(ev, "missing_tool_library_not_reported")
    return ("FAIL" if ev.get("new") else "PASS"), ev


# ----------------------------------------------------------------------------- bm_all, bm_graph, s06, exit_hang, gpu8
def bm_cumask_filter(text: str):
    """Cost of --pmc with and without a kernel filter (measurement), and the documented deadlock workaround:
    co-dependent kernels filtered out of counter collection (CLI regex, input file) must run together like without the
    profiler. Unfiltered --pmc serializes them (documented: the waiter times out)."""
    lines = [ln for ln in text.splitlines() if ln.startswith("filter ")]
    if not lines:
        return none_found("filter")
    tot = {
        m: med([kv(ln).get("total_ms") for ln in lines if ln.startswith(f"filter {m} ")])
        for m in ("none", "pmc", "pmc_filter")
    }
    ev: dict = {
        "total_ms_none": tot["none"],
        "total_ms_pmc_all": tot["pmc"],
        "total_ms_pmc_4_kernels": tot["pmc_filter"],
    }
    gone = [m for m, v in tot.items() if v is None]
    if gone:
        return "INFRA_ERROR", dict(ev, reason="no_total_ms_for:" + ",".join(gone))
    cd = rows(text, "codep ")
    if not cd:  # the co-dependent part is half of the case: a run without it measured nothing there
        return "INFRA_ERROR", dict(ev, reason="no_codep_lines(the_co-dependent_kernel_part_did_not_run)")
    saw: dict = {}
    for ln, d in cd:
        saw.setdefault(ln.split()[1], []).append(d.get("waiter_saw_flag"))
    ev.update({f"codep_{m}_saw_flag": "/".join(str(x if x is not None else "NA") for x in v) for m, v in saw.items()})
    if not all(x == 1 for x in saw.get("none", [None])):
        return "INFRA_ERROR", dict(ev, reason="co-dependent_kernels_fail_without_the_profiler")
    no_result = [
        (ln.split()[1], d.get("rc")) for ln, d in cd if d.get("waiter_saw_flag") is None and ln.split()[1] != "pmc"
    ]
    crashed = [f"{m}:rc{rc}" for m, rc in no_result if rc not in (0, 126, 127, None)]
    if crashed:
        return "FAIL", dict(ev, new="filtered_run_crashed_or_hung:" + ",".join(crashed))
    if no_result or not all(m in saw for m in ("pmc_filter_cli", "pmc_filter_input")):
        why = ",".join(m for m, rc in no_result) or "filtered_modes_not_run"
        return "INFRA_ERROR", dict(ev, reason="no_RESULT_line:" + why)
    checked(ev, "pmc_filter_still_serialized")
    bad = [m for m in ("pmc_filter_cli", "pmc_filter_input") if not all(x == 1 for x in saw.get(m, [None]))]
    if bad:
        return "FAIL", known(
            ev,
            "pmc_filter_still_serialized",
            "filtered_out_co-dependent_kernels_still_serialized(" + ",".join(bad) + ")",
        )
    return "PASS", ev


GRAPH_LINE = re.compile(r"^(bare|kernel|kernel_legacy|sys|sys_inline|pmc) \w+ ")


# configurations of the shared bm_graph run each graph case judges: (graph shapes, traced modes or None for all)
GRAPH_SELECT = {
    "g_01": (("chain", "eager"), None),
    "g_04": (("ooo",), ("kernel", "kernel_legacy", "sys", "sys_inline")),
    "g_06": (("ooo",), ("pmc",)),
}
GRAPH_RC = re.compile(r"\brc=(-?\d+)\s*$")


def graph_oracle(sid: str) -> Callable:  # noqa: C901 - the run's checks in order, then the known crash split
    """bm_graph lines: '<mode> <shape> <args> | mode=... launched=N ... | <graph_trace_check result> rc=<exit>'. The
    graph cases share one run; each judges only its own configurations (GRAPH_SELECT), so one case's failure is not
    another's. A traced run that did not exit 0 fails even when its trace is complete; an unprofiled run that did not
    exit 0 measured nothing (INFRA_ERROR). A traced run killed by SIGSEGV whose crash lines name rocprofiler-sdk's
    signal pool release is the known signal-pool crash (its missing trace too); any other bad run is new."""
    shapes, modes = GRAPH_SELECT[sid]

    def rc(ln: str) -> int | None:
        m = GRAPH_RC.search(ln)
        return int(m.group(1)) if m else None

    def f(text: str):
        lines = [ln for ln in text.splitlines() if GRAPH_LINE.match(ln) and "|" in ln and ln.split()[1] in shapes]
        if not lines:
            return none_found("graph")
        bare = [ln for ln in lines if ln.startswith("bare ")]
        if all("launched=" not in ln for ln in bare):
            return "INFRA_ERROR", {"reason": "graph_bench_did_not_run(build?)"}
        broken = [ln.split("|")[0].strip().replace(" ", "_") for ln in bare if rc(ln) not in (0, None)]
        if broken:
            return "INFRA_ERROR", {"reason": "unprofiled_graph_run_failed:" + ",".join(broken[:4])}
        traced = [ln for ln in lines if not ln.startswith("bare ") and (modes is None or ln.split()[0] in modes)]
        if not traced:
            return "INFRA_ERROR", {"reason": "no_traced_configuration_of_" + "_".join(shapes)}
        bad = [
            ln
            for ln in traced
            if "NO_TRACE" in ln
            or not re.search(r"missing=0\b", ln)
            or not re.search(r"end<=start=0\b", ln)
            or rc(ln) not in (0, None)
        ]
        ev: dict = {
            "shapes": ",".join(shapes),
            "traced_cases": len(traced),
            "bad": len(bad),
            "first_bad": bad[0][:120].replace(" ", "_") if bad else "-",
        }
        if bad:
            crash = crash_after(text, bad[0])
            if crash:
                ev["first_bad_crash"] = " | ".join(crash)[:900]
        if modes:
            ev.update(graph_cost(lines, modes))
        if not bad:
            return "PASS", ev
        pool = [ln for ln in bad if SIGNAL_POOL_RELEASE.matches(rc(ln), "\n".join(crash_after(text, ln)))]
        new = [ln for ln in bad if ln not in pool]
        if pool:
            first = pool[0].split("|")[0].strip().replace(" ", "_")
            ev["known"] = [f"{SIGNAL_POOL_RELEASE.key}:{len(pool)}_runs_died_in_the_signal_pool(first_{first})"]
        if new:
            ev["new"] = new[0][:120].replace(" ", "_")
        return "FAIL", ev

    return f


def crash_after(text: str, line: str) -> list[str]:
    """The '  crash: ' lines a driver printed right after *line* (where a crashed run died: stack frames, glog lines,
    the SDK's pool release), so the crash's signature is in the evidence."""
    return crash_blocks(text).get(line, [])


def graph_cost(lines: list[str], modes: tuple[str, ...]) -> dict:
    """Host microseconds per graph node of *modes* against the unprofiled run of the same configuration (reported)."""
    us = {}
    for ln in lines:
        m = re.search(r"host_us_per_node=([0-9.]+)", ln)
        if m:
            us[tuple(ln.split("|")[0].split())] = float(m.group(1))
    out = {}
    for key, v in us.items():
        base = us.get(("bare", *key[1:]))
        if key[0] in modes and base:
            out[f"{'_'.join(key)}_host_us_per_node_x"] = round(v / base, 2)
    return out


def exit_hang_oracle(text: str):
    """A run must end by itself (hung=0), exit 0 and finish its work (done=1)."""
    r = rows(text, "exit_hang mode=")
    if not r:
        return none_found("exit_hang")
    hung: dict = {}
    bad: list[str] = []
    for _ln, d in r:
        h = hung.setdefault(d["mode"], [0, 0])
        h[0] += d.get("hung", 0)
        h[1] += 1
        if not d.get("hung") and (d.get("rc") != 0 or d.get("done") != 1):
            bad.append(f"{d['mode']}:rc{d.get('rc')}/done{d.get('done')}")
    ev: dict = {f"hung_{m}": f"{h}/{n}" for m, (h, n) in hung.items()}
    if bad:
        ev["failed_runs"] = ",".join(bad[:6])
    fail = any(h for h, n in hung.values()) or bad
    return ("FAIL" if fail else "PASS"), (dict(ev, new=",".join(f"{k}={v}" for k, v in ev.items())) if fail else ev)


# ----------------------------------------------------------------------------- experiment drivers
HYP_LOG = re.compile(r"^log L=(\d+) mode=(\w+) run=(\w+) rc=(-?\d+|None)(.*)$", re.M)
HYP_OPS = ("launch", "launch_sync")
HYP_MODES = ("bare", "kt")  # bare: no profiler (control), kt: under --kernel-trace
HYP_LOAD = re.compile(r"^   (bare|kt): rc=(-?\d+|None)(.*)$", re.M)


def _int_or_none(s: str) -> int | None:
    return None if s == "None" else int(s)


def hyp_verdict(ev: dict, missing: list[str], runs: list[dict], empty: list[tuple[str, bool]]):
    """The measurement verdict of bm_hyp's runs: a missing run line or a failed / empty control run measured nothing
    (INFRA_ERROR); a profiled run that did not exit 0 or printed no value is a finding (FAIL); else PASS."""
    if missing:
        return "INFRA_ERROR", dict(ev, reason="no_line_for:" + ",".join(missing))
    control = exits(ev, runs)
    control_empty = [w for w, profiled in empty if not profiled]
    if control or control_empty:
        ev = {k: x for k, x in ev.items() if k not in ("known", "new")}
        why = control or ("no_value_without_a_profiler:" + ",".join(control_empty))
        return "INFRA_ERROR", dict(ev, reason=why)
    for w, profiled in empty:
        if profiled:
            add_new(ev, f"{w}:no_value_from_the_profiled_run")
    if ev.get("new") or ev.get("known"):
        return "FAIL", ev
    return "PASS", dict(ev, kind="measurement")


def hyp_cost(text: str, levels: tuple[str, ...]):
    """a_01 / i_05: one value per (AMD_LOG_LEVEL, mode, op) bm_hyp runs (``log L= mode= run= rc= BENCH ...``)."""
    got = {(lvl, m, op): (_int_or_none(rc), rest) for lvl, m, op, rc, rest in HYP_LOG.findall(text)}
    if not got:
        return none_found("log_BENCH")
    ev: dict = {}
    missing, runs, empty = [], [], []
    for lvl in levels:
        for m in HYP_MODES:
            for op in HYP_OPS:
                name = f"{op}_{m}_L{lvl}"
                if (lvl, m, op) not in got:
                    missing.append(name)
                    continue
                rc, rest = got[(lvl, m, op)]
                ns = re.search(r"BENCH op=\w+.*?ns_per_op=([\d.]+)", rest)
                ev[f"{name}_ns"] = float(ns.group(1)) if ns else None
                runs.append({"rc": rc, "profiled": m == "kt", "where": name})
                if rc == 0 and ns is None:
                    empty.append((name, m == "kt"))
    return hyp_verdict(ev, missing, runs, empty)


def hyp_load(text: str):
    """i_07: per mode the per-module load times, the total, and the program's own unload count with ``failed=0``."""
    sec = text.split("=== module load", 1)[-1] if "=== module load" in text else ""
    got = {m: (_int_or_none(rc), rest) for m, rc, rest in HYP_LOAD.findall(sec)}
    if not got:
        return none_found("module_load")
    ev: dict = {}
    missing, runs, empty = [], [], []
    for m in HYP_MODES:
        if m not in got:
            missing.append(m)
            continue
        rc, rest = got[m]
        total = re.search(r"total_s=([\d.]+)", rest)
        failed = re.search(r"\bfailed=(\d+)", rest)
        ev[f"load_total_s_{m}"] = float(total.group(1)) if total else None
        ev[f"unload_failed_{m}"] = int(failed.group(1)) if failed else None
        ev[m] = rest.strip()[:60].replace(" ", "_")
        runs.append({"rc": rc, "profiled": m == "kt", "where": f"module_load_{m}"})
        if rc == 0 and (total is None or failed is None):
            empty.append((f"module_load_{m}", m == "kt"))
        elif rc == 0 and int(failed.group(1)) > 0:
            if m == "kt":
                add_new(ev, f"module_load_kt:unload_failed={failed.group(1)}")
            else:
                empty.append((f"module_load_bare(unload_failed={failed.group(1)})", False))
    return hyp_verdict(ev, missing, runs, empty)


def hyp_oracle(key: str) -> Callable:
    """bm_hyp cases: api (a_01: launch cost at AMD_LOG_LEVEL 0), log7 (i_05: levels 0 and 7), copy (i_09), load (i_07).
    Every run the driver makes must have printed its exit status and value."""

    def f(text: str):
        if key == "api":
            return hyp_cost(text, ("0",))
        if key == "log7":
            return hyp_cost(text, ("0", "7"))
        if key == "copy":
            return copy_records(text)
        if key == "load":
            return hyp_load(text)
        return "INFRA_ERROR", {}

    return f


COPIES_ISSUED = 21  # hyp_copy_timing: 10 + 1 timed + 10 host-to-device copies


def copy_records(text: str):
    """i_09: the copy trace of each traced run holds every copy the program issued; the program's own copy timing
    without a profiler is reported. A run that did not exit 0 or wrote no copy trace is a failure (new)."""
    bare = re.search(r"^   bare: .*\d", text, re.M)
    lines = dict(re.findall(r"^   (memory_copy|sys-trace memory_copy) rows: (.*)$", text, re.M))
    ev: dict = {"issued": COPIES_ISSUED}
    if not bare:
        return "INFRA_ERROR", dict(ev, reason="copy_timing_program_printed_nothing_without_a_profiler")
    if set(lines) != {"memory_copy", "sys-trace memory_copy"}:
        return "INFRA_ERROR", dict(
            ev,
            reason="no_copy_record_line_for:"
            + ",".join(t for t in ("memory_copy", "sys-trace memory_copy") if t not in lines),
        )
    bad = []
    for tag, rest in lines.items():
        key = "copy_records_" + ("sys_trace" if tag.startswith("sys") else "memory_copy_trace")
        n = re.match(r"(\d*)", rest).group(1)
        rc = re.search(r"\brc=(-?\d+)", rest)
        ev[key] = int(n) if n else None
        if rc and rc.group(1) != "0":
            bad.append(f"{key}:rc{rc.group(1)}")
        elif ev[key] != COPIES_ISSUED:
            bad.append(f"{key}:{ev[key] if ev[key] is not None else 'no_copy_trace'}_of_{COPIES_ISSUED}")
    if bad:
        return "FAIL", dict(ev, failed=",".join(bad), new=",".join(bad))
    return "PASS", ev


CHILD_CASES = ("exec", "exec_noenv", "exec_exit", "fork_clean", "fork_after_hip")
CHILD_MODES = ("kernel", "kernel_legacy", "sys")


def children_oracle(text: str):
    """mp_02: which children get profiled is documented behaviour (reported); every run must exit 0: a profiled run
    that did not is a finding, a run without the profiler that did not (or a missing run) measured nothing."""
    tr = re.findall(r"TRACE pid=(\S+) records=(\d+) parent_kernel=(\d+) child_kernel=(\d+)", text)
    if not tr:
        return none_found("TRACE")
    kids = sum(int(c) for _, _, _, c in tr)
    ev: dict = {"trace_files": len(tr), "child_kernel_records": kids}
    ran = {
        (c, m): _int_or_none(rc)
        for c, m, rc in re.findall(r"^\s+RUN case=(\w+) mode=(\w+) rc=(-?\d+|None)", text, re.M)
    }
    bare = {c: _int_or_none(rc) for c, rc in re.findall(r"^\s+BARE case=(\w+) rc=(-?\d+|None)", text, re.M)}
    missing = [f"{c}-{m}" for c in CHILD_CASES for m in CHILD_MODES if (c, m) not in ran]
    if missing:
        return "INFRA_ERROR", dict(ev, reason="no_run_line_for:" + ",".join(missing[:6]))
    runs = [{"rc": rc, "profiled": False, "where": f"{c}_without_a_profiler"} for c, rc in bare.items()]
    runs += [{"rc": rc, "profiled": True, "where": f"{c}-{m}"} for (c, m), rc in ran.items()]
    control = exits(ev, runs)
    if control:
        ev = {k: x for k, x in ev.items() if k not in ("known", "new")}
        return "INFRA_ERROR", dict(ev, reason=control)
    if ev.get("new"):
        return "FAIL", ev
    return "PASS", dict(ev, kind="measurement")


# ----------------------------------------------------------------------------- options, combinations, observation
def opt_oracle(names: str, check: Callable, shipped_apps: bool = False) -> Callable:
    """shipped_apps: the workloads are sample programs of the ROCm install (rocDecode, rocJPEG), not built by the test;
    a missing one means this install has no samples (SKIP_UNSUPPORTED, judged on what is there)."""

    def f(text: str):
        res = {ln.split()[1]: ln for ln in text.splitlines() if ln.startswith("opt ")}
        if not res:
            return none_found("opt")
        if all("skipped=unsupported(" in ln for ln in res.values()):
            return "SKIP_UNSUPPORTED", {"reason": "not_on_this_gpu"}
        absent = [n for n in names.split() if shipped_apps and "missing_app=" in res.get(n, "")]
        gone = [n for n in names.split() if re.search(r"missing_(app|input)=", res.get(n, "")) and n not in absent]
        if gone:
            return "INFRA_ERROR", {
                "reason": "workload_missing_for:" + ",".join(gone),
                "missing": re.search(r"missing_\w+=(\S+)", res[gone[0]]).group(1),
            }
        if absent and len(absent) == len([n for n in names.split() if n in res]):
            return "SKIP_UNSUPPORTED", {
                "reason": "sample_programs_not_in_this_ROCm_install:" + ",".join(absent),
                "missing": re.search(r"missing_app=(\S+)", res[absent[0]]).group(1),
            }
        if absent:
            res = {k: v for k, v in res.items() if k not in absent}
            v, ev = check(res)
            return v, dict(ev, not_installed=",".join(absent))
        return check(res)

    return f


def bad_regex_outcome(line: str) -> str:
    """An invalid kernel-name regex with kernel trace alone: refused (the shared refusal rule, node_helper/refusal.py,
    with a message that names the regex) or ignored (the application runs to its end) = documented; an abort (uncaught
    std::runtime_error before main, exit 134) = known; another signal or a time limit = crashed; anything else (a silent
    failure) = new."""
    d = kv(line)
    rc = rc_of(d)
    if not line:
        return "not_run"
    if rc == 134 and (d.get("regex_exception") or 0) > 0:
        return "abort"
    if rc == 0 and (d.get("app_done") or 0) > 0:
        return "ignored"
    r = refusal_outcome(rc, line, program_ran=(d.get("app_done") or 0) > 0)
    if r.refused and (d.get("names_regex") or 0) > 0:
        return "refused"
    if r.why.startswith(("crashed", "time_limit")):
        return "crashed"
    return "silent_failure"


def opt01(res: dict):
    names = ("units", "mangled", "truncate", "trunc_pmc_regex", "mangled_pmc_regex")
    ok = all(kv(res.get(n, "")).get("rc") == 0 for n in names)
    ok = ok and "_Z" in res.get("mangled", "") and "counter_collection.csv:800" in res.get("trunc_pmc_regex", "")
    ev: dict = {
        "mangled_names": "_Z" in res.get("mangled", ""),
        "regex_on_truncated": "counter_collection.csv:800" in res.get("trunc_pmc_regex", ""),
    }
    new: list[str] = []
    if not ok:
        ev["failed"] = "naming_or_regex_runs"
        new.append("naming_or_regex_runs")
    aborts = []
    checked(ev, "invalid_kernel_regex_abort")
    for n in ("kt_bad_include", "kt_bad_exclude"):
        o = bad_regex_outcome(res.get(n, ""))
        ev[n] = o
        if o == "abort":
            aborts.append(n)
        elif o not in ("ignored", "refused"):
            new.append(f"{n}:{o}")
    if aborts:
        known(ev, "invalid_kernel_regex_abort", ",".join(aborts))
    if new:
        ev["new"] = ",".join(new)
    return ("PASS" if ok and not aborts and not new else "FAIL"), ev


def opt02(res: dict):
    """Agent numbering per --agent-index mode (a measurement): every mode must have run (exit 0) and traced kernels on
    an agent, else the measurement is missing (INFRA_ERROR)."""
    names = ("agent_absolute", "agent_relative", "agent_type-relative")
    ags = {n: (re.search(r"agents=\[([^\]]*)\]", res.get(n, "")) or [None, "?"])[1] for n in names}
    ev = {k: v.replace(" ", "_") for k, v in ags.items()}
    missing = [n for n in names if kv(res.get(n, "")).get("rc") != 0 or ags[n].strip() in ("", "?")]
    if missing:
        return "INFRA_ERROR", dict(ev, reason="agent_index_runs_without_records:" + ",".join(missing))
    return "PASS", ev | {"kind": "measurement"}


def opt06(res: dict):
    """An unknown --sdk-version / --sdk-soversion falls back to the default library (documented: "Fallback to default
    library if specific version not found"): the runs must trace, and so must the valid --sdk-soversion 1 (the
    control that shows the option itself works)."""
    pre = "PRELOAD_PROBE_LOADED" in res.get("preload", "")
    ev: dict = {"preload_loaded": pre}
    bad = []
    if "preload" in res:
        exits(ev, [{"rc": rc_of(kv(res["preload"])), "profiled": True, "where": "preload"}])
    for n in ("sdk_version_bad", "sdk_soversion_bad", "sdk_soversion_1"):  # sdk_soversion_1: the valid control
        line = res.get(n, "")
        traced = kv(line).get("rc") == 0 and re.search(r"kernel_trace\.csv:[1-9]", line) is not None
        ok = "traced" if n == "sdk_soversion_1" else "fell_back_and_traced"
        ev[n] = ok if traced else (f"rc{kv(line).get('rc', 'NA')}" if line else "not_run")
        note = re.search(r"note=\[([^\]]*)\]", line)
        if note and note.group(1):
            ev[n + "_messages"] = note.group(1)[:120]
        if not traced:
            bad.append(n)
    if not pre:
        bad.append("preload")
    for b in bad:
        add_new(ev, b)
    return ("FAIL" if ev.get("new") else "PASS"), ev


# opt_07 configs whose failure is a known product defect, with the exit statuses the defect text names (abort 134,
# a hang stopped at the time limit 124, SIGBUS 135 after the reset); the other thread-trace options must run
ATT_OPTION_KNOWN = {
    "att_buf_1mb": ("att_small_buffer_abort", (134,)),
    "att_no_intercept": ("att_no_intercept_all_se", (134, 124)),
    "att_consecutive": ("att_consecutive_reset", (135, 124)),
}


OPT07_NAMES = ("att_base", "att_res_hsa", "att_res_default", "att_buf_1mb", "att_serialize", "att_noserialize")
OPT07_RISKY_NAMES = ("att_no_intercept", "att_consecutive")
# configurations that trace every shader engine (--att-shader-engine-mask with every SE): a trace cut at the buffer's
# per-SE share without a buffer-full message there is the known defect
ATT_ALL_SE = {"att_base", "att_res_hsa", "att_res_default", "att_buf_1mb", "att_no_intercept"}
ATT_CUT_MIN_KB = 1024


def att_cut(d: dict) -> bool:
    """Several per-SE trace files of exactly the largest size (at least 1 MB): the trace was cut at the buffer's per-SE
    share."""
    return (d.get("att_at_max") or 0) >= 2 and (d.get("att_max_kb") or 0) >= ATT_CUT_MIN_KB


def att_options(res: dict, names: tuple[str, ...]):
    """Thread-trace option runs: each must exit 0 (a known defect only with its documented exit status) and write
    non-empty trace files; a trace cut at the buffer's per-SE share is the known silent buffer-full defect where every
    SE is traced (reported when the run said the buffer was full), else new."""
    risky = [n for n in names if "skipped=risky(" in res.get(n, "")]
    ev: dict = {n: "skipped_risky" if n in risky else kv(res.get(n, "")).get("rc", "NA") for n in names}
    bad = [n for n in names if ev[n] not in (0, "skipped_risky")]
    ev["aborted"] = ",".join(bad) or "-"
    checked(ev, *(ATT_OPTION_KNOWN[n][0] for n in names if n in ATT_OPTION_KNOWN and n not in risky))
    sig = [n for n in bad if n in ATT_OPTION_KNOWN and ev[n] in ATT_OPTION_KNOWN[n][1]]
    for n in sig:
        known(ev, ATT_OPTION_KNOWN[n][0], f"{n}:rc{ev[n]}")
    for n in bad:
        if n not in sig:
            add_new(ev, n)
    for n in names:
        if ev[n] != 0:
            continue
        d = kv(res[n])
        if not d.get("att_nonempty"):
            add_new(ev, f"{n}:no_trace_data")
            continue
        if n in ATT_ALL_SE:
            checked(ev, "att_buffer_full_silent")
        if not att_cut(d):
            continue
        cut = f"{n}:{d.get('att_at_max')}_files_at_{d.get('att_max_kb')}KB"
        if d.get("att_full_msgs"):
            reported(ev, f"{cut}: trace cut at the buffer's per-SE share, with a buffer-full message (not judged)")
        elif n in ATT_ALL_SE:
            known(ev, "att_buffer_full_silent", cut)
        else:
            add_new(ev, f"{cut}_trace_cut_without_a_message")
    return ("FAIL" if ev.get("new") or ev.get("known") else "PASS"), ev


def opt07(res: dict):
    return att_options(res, OPT07_NAMES)


def opt07_risky(res: dict):
    """The risky thread-trace options (their own case, run only where allowed)."""
    return att_options(res, OPT07_RISKY_NAMES)


def opt08(res: dict):
    """OMPT is a rocpd-only trace (documented): judged are OMPT records in rocpd, and, when a CSV-only run has no OMPT
    data, a run-time warning that says so."""
    csv_has = "ompt" in res.get("ompt_csv", "").lower().split("files=[", 1)[-1].split("]")[0]
    db_has = re.search(r"region:\d+", res.get("ompt_rocpd", "")) is not None
    warned = (kv(res.get("ompt_csv", "")).get("ompt_warning") or 0) > 0
    ev: dict = {"ompt_in_rocpd": db_has, "ompt_in_csv": csv_has, "csv_run_warns": warned}
    if "ompt_csv" in res:
        checked(ev, "ompt_rocpd_only_no_warning")
    if not db_has:
        ev["new"] = "no_OMPT_records_in_rocpd"
    elif not csv_has and not warned:
        known(ev, "ompt_rocpd_only_no_warning", "no_run-time_warning_that_OMPT_is_rocpd-only")
    return ("FAIL" if "new" in ev or "known" in ev else "PASS"), ev


def opt09(res: dict):
    j_csv = re.search(r"rocjpeg_api_trace.csv:(\d+)", res.get("rocjpeg_csv", ""))
    j_db = re.search(r"region:(\d+)", res.get("rocjpeg_rocpd", ""))
    d_csv = re.search(r"rocdecode_api_trace.csv:(\d+)", res.get("rocdecode_csv", ""))
    d_db = re.search(r"region:(\d+)", res.get("rocdecode_rocpd", ""))
    ev: dict = {
        "rocjpeg_csv": j_csv.group(1) if j_csv else 0,
        "rocjpeg_rocpd": j_db.group(1) if j_db else 0,
        "rocdecode_csv": d_csv.group(1) if d_csv else 0,
        "rocdecode_rocpd": d_db.group(1) if d_db else 0,
    }
    bad = [
        lib
        for lib, csv_, db, ran in (
            ("rocjpeg", j_csv, j_db, "rocjpeg_csv" in res),
            ("rocdecode", d_csv, d_db, "rocdecode_csv" in res),
        )
        if ran and not (csv_ and db)
    ]
    exits(ev, [{"rc": rc_of(kv(line)), "profiled": True, "where": n} for n, line in res.items()])
    jdb = res.get("rocjpeg_rocpd", "")
    # the defect's signature: the rocpd run exited 0 and wrote a database that has no rocJPEG region
    db_written = rc_of(kv(jdb)) == 0 and re.search(r"\.db:\{", jdb) is not None
    if "rocjpeg_rocpd" in res:
        checked(ev, "rocjpeg_rocpd_missing")
    if "rocjpeg" in bad and j_csv and not j_db and db_written:
        known(ev, "rocjpeg_rocpd_missing", "rocJPEG_records_missing_from_rocpd")
        bad.remove("rocjpeg")
    for b in bad:
        add_new(ev, b)
    return ("FAIL" if ev.get("new") or ev.get("known") else "PASS"), ev


def att_fault_signature(text: str, name: str) -> bool:
    """The gfx1151 multi-kernel thread-trace fault of a CRASH row: its run stopped at the time limit (rc 124 or 137) and
    the driver's ``combo_att_signature`` line shows a kernel-log page fault at the thread-trace address or rocprofv3's
    queue-sync timeout line."""
    rows = re.findall(rf"^combo {re.escape(name)} fmt=\S+ rc=(-?\d+) ", text, re.M)
    sig = re.findall(
        rf"^combo_att_signature {re.escape(name)} fmt=\S+ fault_addr=(\d+) queue_sync_timeout=(\d)", text, re.M
    )
    hung = any(int(rc) in (124, 137) for rc in rows)
    return hung and any(int(f) > 0 or s == "1" for f, s in sig)


def combo_oracle(part: str) -> Callable:
    """combo_matrix's classification (``PAIRS: {...}`` / ``FORMATS: {...}`` and its CRASH / LOST rows). formats: every
    format must exit 0; the rocpd run is the reference and is judged for crashes too; csv record counts per kind are
    compared with rocpd's (in the driver); json, pftrace and otf2 are checked for exit status and an output file only.
    A configuration skipped for the boot's SPM budget makes a run without failures INCONCLUSIVE."""

    def f(text: str):
        m = re.search(r"PAIRS: (\{.*\})", text)
        fm = re.search(r"FORMATS: (\{.*\})", text)
        if not m and not fm:
            return none_found("PAIRS/FORMATS")
        p = ast.literal_eval(m.group(1)) if m else {}
        q = ast.literal_eval(fm.group(1)) if fm else {}
        ev: dict = {"pairs": str(p).replace(" ", ""), "formats": str(q).replace(" ", "")}
        mine = p if part == "pairs" else q
        if not mine.get("OK"):  # nothing ran (build, tool or every run refused): no combination was checked
            return "INFRA_ERROR", dict(ev, reason=f"no_{part}_run_completed")
        if re.search(r"^combo spm@csv fmt=csv rc=", text, re.M):
            checked(ev, "spm_output_rocpd_only")
        bad = p.get("CRASH", 0) + p.get("LOST", 0) + q.get("CRASH", 0) + q.get("LOST", 0)
        budget = re.findall(rf"^combo (\S+) fmt=\S+ skipped=unsupported\({SPM_BUDGET}\)", text, re.M)
        if not bad and budget:  # a pass would claim configurations that never ran
            why = "configurations_not_run(" + skip_reason([SPM_BUDGET]) + "):" + ",".join(budget)
            return "INCONCLUSIVE", dict(ev, reason=why)
        if not bad:
            return "PASS", ev
        # SPM data is written only to rocpd: -f csv has no SPM samples and, with SPM alone, no kernel records; every
        # other loss or crash is new
        rows_ = re.findall(r"^\s+(LOST|CRASH)\s+(\S+)", text, re.M)
        kn = [n for o, n in rows_ if o == "LOST" and n == "spm@csv"]
        gfx1151 = re.search(r"^lab_gfx=gfx1151\b", text, re.M) is not None
        att_hang = [n for o, n in rows_ if o == "CRASH" and gfx1151 and att_fault_signature(text, n)]
        other = [f"{o}:{n}" for o, n in rows_ if not (o == "LOST" and n == "spm@csv") and n not in att_hang]
        if kn:
            known(ev, "spm_output_rocpd_only", ",".join(kn))
        if gfx1151:
            checked(ev, "att_multi_kernel_fault")
        if att_hang:
            known(ev, "att_multi_kernel_fault", ",".join(att_hang))
        if other or len(rows_) < bad:
            ev["new"] = ",".join(other) or "unlisted_losses"
        att = [n for o, n in rows_ if o == "CRASH" and "att" in n.split("+") and n not in att_hang]
        if att and re.search(r"^lab_gfx=gfx1151\b", text, re.M):
            reported(
                ev,
                f"{','.join(att)}: thread trace of several dispatches in one run on gfx1151 hung or crashed; a minimal "
                "thread-trace program with several kernels does the same outside this test (a GPU page fault from the "
                "thread-trace client SQG, then a hang at exit): a product failure, judged new",
            )
        return "FAIL", ev

    return f


def obs_oracle(prefix: str, check: Callable) -> Callable:
    """An observation's lines; one '<prefix> unavailable why=[...]' line (the node cannot observe it: no host pid
    namespace for KFD sysfs, no systemd user scope) makes the case not applicable here."""

    def f(text: str):
        r = rows(text, prefix)
        if not r:
            return none_found(prefix.strip())
        m = next((re.search(r" unavailable why=\[(.*)\]", ln) for ln, _d in r if " unavailable why=[" in ln), None)
        if m:
            return "SKIP_UNSUPPORTED", {"reason": f"{prefix.strip()} cannot be observed on this node: {m.group(1)}"}
        return check(r)

    return f


CORE_MODES = ("none", "kt", "sys", "pmc")  # modes every GPU runs (labcommon.Hw.modes drops only pcs, spm, att)


def measured(r, value: Callable, what: str, prefix: str = ""):
    """A measurement per mode: the run without the profiler and every profiled mode the driver ran need a value.
    A profiled run that did not exit 0 is a failure (new); a mode without a value, a missing core mode or a failed
    control run measured nothing (INFRA_ERROR)."""
    ev: dict = {}
    rcs: dict = {}
    for ln, d in r:
        m = ln.split()[1]
        ev[f"{prefix}{m}"] = value(ln, d)
        rcs[m] = d.get("rc")
    if rcs.get("none") not in (0, None) or ev.get(f"{prefix}none") is None:
        return "INFRA_ERROR", dict(ev, reason=f"no_{what}_without_a_profiler(rc={rcs.get('none')})")
    hip = {ln.split()[1]: kv(ln).get("hipfail") for ln, _d in r}
    failed = [
        f"{m}:rc{rc}" + (f"(hip_call_failed:{hip[m]})" if hip.get(m) else "")
        for m, rc in rcs.items()
        if m != "none" and rc not in (0, None)
    ]
    if failed:
        return "FAIL", dict(ev, failed=",".join(failed), new="profiled_run_failed:" + ",".join(failed))
    missing = [m for m in CORE_MODES if m not in rcs] + [m for m in rcs if ev[f"{prefix}{m}"] is None]
    if missing:
        return "INFRA_ERROR", dict(ev, reason=f"no_{what}_for_modes:" + ",".join(missing))
    return "PASS", dict(ev, kind="measurement")


def ob12(r):
    return measured(r, lambda ln, d: d.get("max") if d.get("samples") else None, "occupancy_samples")


def ob13(r):
    def cpu_ms(ln, d):
        m = re.search(r"usage_usec (\d+)", ln)
        return round(int(m.group(1)) / 1000, 1) if m else None

    return measured(r, cpu_ms, "cpu.stat_values", prefix="cpu_ms_")


def ob15(r):
    """evicted_ms of a victim that stayed alive through all 10 neighbour runs, per neighbour mode (reported); a victim
    without a KFD entry, one that ended early, fewer neighbour runs or a plain neighbour that did not exit 0 measured
    nothing (INFRA_ERROR); a profiled neighbour that did not exit 0 is a finding."""
    ev = {d.get("neighbour"): d.get("evicted_ms_during_10_neighbours") for ln, d in r}
    bad = [
        f"{d.get('neighbour')}:"
        + (
            "victim_without_a_KFD_entry"
            if d.get("kfd_entry") == "missing"
            else f"victim_alive_at_end={d.get('victim_alive_at_end')},neighbour_runs={d.get('neighbour_runs')}"
        )
        for ln, d in r
        if d.get("kfd_entry") == "missing" or d.get("victim_alive_at_end") != "yes" or d.get("neighbour_runs") != 10
    ]
    if bad:
        return "INFRA_ERROR", dict(ev, reason="nothing_measured:" + ";".join(bad))
    runs = []
    for _ln, d in r:
        nb = str(d.get("neighbour"))
        for i, x in enumerate(str(d.get("neighbour_rcs", "")).split(","), 1):
            if x.strip():
                rc = int(x) if x.strip().lstrip("-").isdigit() else None
                runs.append({"rc": rc, "profiled": nb != "plain", "where": f"{nb}_neighbour_run_{i}"})
    control = exits(ev, runs)
    if control:
        ev = {k: x for k, x in ev.items() if k not in ("known", "new")}
        return "INFRA_ERROR", dict(ev, reason=control)
    if ev.get("new"):
        hip = {str(d.get("neighbour")): d.get("neighbour_hipfail") for _ln, d in r if d.get("neighbour_hipfail") != "-"}
        if hip:
            ev["neighbour_hip_call_failed"] = ";".join(f"{k}:{v}" for k, v in hip.items())
        return "FAIL", ev
    return "PASS", ev | {"kind": "measurement"}


def spm_cost_oracle(text: str):
    """Median wall time per SPM mode and the traced-dispatch ratio per thread-trace mode, from runs that exited 0; a
    profiled run that did not exit 0 is a failure, not a cost."""
    r = [(ln, d) for ln, d in rows(text, "spm mode=") if "skipped=" not in ln]
    skipped = [ln for ln in text.splitlines() if ln.startswith("spm mode=") and "skipped=" in ln]
    if not r:
        return none_found("spm")
    att = rows(text, "att mode=")
    ev: dict = {
        f"wall_{m}": med([d.get("wall_s") for ln, d in r if d.get("mode") == m and d.get("rc") == 0])
        for m in ("kt", "spm")
    }
    ev |= {
        f"att_ratio_{m}": med([d.get("ratio") for ln, d in att if d.get("mode") == m and d.get("rc") == 0])
        for m in ("default", "full")
    }
    failed = [f"{ln.split()[0]}_{d.get('mode')}:rc{d.get('rc')}" for ln, d in r + att if d.get("rc") != 0]
    if ev["wall_kt"] is None:
        return "INFRA_ERROR", dict(ev, reason="no_kernel_trace_run_exited_0")
    if skipped:
        m = re.search(r"unsupported\((\w+)\)", skipped[0])
        ev["spm_run"] = "skipped:" + (m.group(1) if m else "?")
    if failed:
        return "FAIL", dict(ev, failed=",".join(failed[:6]), new=",".join(failed[:6]))
    if any(f"unsupported({SPM_BUDGET})" in ln for ln in skipped):  # a pass would claim an SPM cost never measured
        why = "configurations_not_run(" + skip_reason([SPM_BUDGET]) + "):spm"
        return "INCONCLUSIVE", dict(ev, reason=why)
    return "PASS", ev | {"kind": "measurement"}


def t22(text: str):
    """Window APIs: 30 steps of 4 x (matmul + scale) = 8 kernels per step; the window covers steps 10..19 = 80 kernels.
    torch.cuda.profiler.start/stop are no-ops on ROCm (hipProfilerStart returns hipErrorNotSupported): under
    --selected-regions nothing is recorded there. Reported, not judged. The ROCTx library must be the one of the ROCm
    build under test: without it the case is INFRA_ERROR."""
    if "window roctx_library_missing=1" in text:
        return "INFRA_ERROR", {
            "reason": "librocprofiler-sdk-roctx is missing from the ROCm build under test ($ROCM_PATH/lib)"
        }
    m = {
        (mode, opts): (int(rc), int(n))
        for mode, opts, rc, n in re.findall(r"window mode=(\w+) opts=\[([^\]]*)\] rc=(\d+) kernels=(\d+)", text)
    }
    if len(m) < 4:
        return none_found("window")
    ev: dict = {f"kernels_{mode}{'_sel' if opts else ''}": n for (mode, opts), (rc, n) in m.items()}
    ev["rc_nonzero"] = sum(1 for rc, n in m.values() if rc != 0)
    roctx = m.get(("roctx", "--selected-regions"), (1, -1))
    torch_sel = m.get(("torch", "--selected-regions"), (1, -1))
    ev["torch_start_stop_windows"] = int(torch_sel[1] == 80)
    ok = roctx[1] == 80 and ev["rc_nonzero"] == 0
    return ("PASS" if ok else "FAIL"), (
        ev if ok else dict(ev, new="roctx_window_not_exactly_80_kernels_or_a_run_failed")
    )
